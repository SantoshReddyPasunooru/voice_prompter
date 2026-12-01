"""Programmatic entry point: send one message to the app, get the reply
text — or a pending clarifying question if the clarifier paused the run.

Uses a SQLite-backed session service (not InMemoryRunner) so prompt
history survives between CLI invocations, matching what `adk web`/`adk
run` already do with their own .adk/session.db.

Phase 19 (roadmap_jarvis_ui.md, "Action layer"): a second, separate
Runner (_get_fast_path_runner) wraps just the executor LlmAgent as its
own root_agent -- no context_gatherer/clarifier/reprompter. run_text
routes a request there instead of the full pipeline when
fast_path.is_fast_path_request matches (a zero-cost, deterministic
check -- see its own module docstring for why this one stays a plain
heuristic rather than Phase 20's small classifier-call approach). Shares
the full pipeline's session_service/memory_service and App name, so a
fast-path turn and a full-pipeline turn in the same session read/write
the same session row -- only the agent tree used for any one given turn
differs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from google.adk.apps import App, ResumabilityConfig
from google.adk.memory import SqliteMemoryService
from google.adk.runners import Runner
from google.adk.sessions.sqlite_session_service import SqliteSessionService

# Private module, but this is the only place these tools' function-call
# names are defined — same situation as EventsCompactionConfig in agent.py.
# Hardcoding the literals instead would silently drift out of sync if ADK
# ever renames them; importing them fails loudly instead.
#
# REQUEST_CONFIRMATION_FUNCTION_CALL_NAME is a second, distinct pause
# mechanism from request_input, not a hypothetical -- live-verified to be
# the one Gemini's own computer-use action schema actually reaches for:
# the model tags a consequential action (e.g. a destructive form submit)
# with `safety_decision: {decision: "require_confirmation"}` directly on
# the action call itself, and ADK's ComputerUseTool intercepts it BEFORE
# running, pausing on this call instead of request_input. Without handling
# it here too, that pause would go undetected below (no pending match, no
# final_text) and _drive would raise RuntimeError instead of surfacing it.
from google.adk.utils._function_call_names import (
    REQUEST_CONFIRMATION_FUNCTION_CALL_NAME,
    REQUEST_INPUT_FUNCTION_CALL_NAME,
)
from google.genai import types

from voice_prompter.agent import app
from voice_prompter.agents.executor import build_executor
from voice_prompter.config import check_credentials, load_settings
from voice_prompter.fast_path import is_fast_path_request
from voice_prompter.tools.safety import AllowList

DEFAULT_SESSION_DB_PATH = load_settings().project_root / ".adk" / "session.db"
DEFAULT_MEMORY_DB_PATH = load_settings().project_root / ".adk" / "memory.db"

_runner: Runner | None = None
_fast_path_runner: Runner | None = None
_checked_credentials = False


@dataclass(frozen=True)
class PendingClarification:
    """A paused run waiting for an answer -- either the clarifier's own
    clarifying question (call_name == REQUEST_INPUT_FUNCTION_CALL_NAME), or
    the executor's computer-use action schema requesting confirmation
    before a consequential click/type/submit (call_name ==
    REQUEST_CONFIRMATION_FUNCTION_CALL_NAME). `question` is phrased as a
    yes/no prompt for the latter so cli.py/server.py's existing "question"
    display/speech path renders it unmodified -- no separate confirmation
    UI needed, matching the rest of this pipeline's existing surface."""

    call_id: str
    call_name: str
    question: str
    is_fast_path: bool = False
    """Whether this pause happened on the Phase 19 fast-path runner (a
    bare executor, no context_gatherer/clarifier/reprompter) rather than
    the full pipeline -- resume_with_answer needs this to resume against
    the SAME root agent that actually paused, not the full pipeline's
    SequentialAgent, which never ran this turn at all."""


@dataclass(frozen=True)
class RunResult:
    """Either a finished run (final_text set) or one paused for a
    clarifying question (pending set) — never both."""

    final_text: str | None = None
    pending: PendingClarification | None = None


def _get_runner() -> Runner:
    global _runner
    if _runner is None:
        db_path = Path(DEFAULT_SESSION_DB_PATH)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        memory_service = None
        if load_settings().memory_enabled:
            memory_db_path = Path(DEFAULT_MEMORY_DB_PATH)
            memory_db_path.parent.mkdir(parents=True, exist_ok=True)
            memory_service = SqliteMemoryService(db_path=str(memory_db_path))
        _runner = Runner(
            app=app,
            session_service=SqliteSessionService(db_path=str(db_path)),
            memory_service=memory_service,
        )
    return _runner


def _get_fast_path_runner() -> Runner:
    """Phase 19: a SEPARATE Runner wrapping just the executor LlmAgent as
    its own root_agent -- no context_gatherer/clarifier/reprompter at
    all. Shares the main runner's session_service/memory_service (built
    first, as a side effect, if not already) and uses the SAME App name,
    so a fast-path turn and a full-pipeline turn in the same session_id
    read/write the same underlying session row -- conversation history
    stays consistent either way, just the agent tree used for any one
    given turn differs."""
    global _fast_path_runner
    if _fast_path_runner is None:
        main_runner = _get_runner()
        settings = load_settings()
        allow_list = AllowList.from_paths(list(settings.context_roots))
        executor_agent = build_executor(
            allow_list=allow_list,
            computer_use_enabled=settings.integrations["computer_use"],
            bash_tool_enabled=settings.integrations["bash_tool"],
            gate_on_final_prompt=False,
        )
        fast_app = App(
            name=app.name,
            root_agent=executor_agent,
            resumability_config=ResumabilityConfig(is_resumable=True),
        )
        _fast_path_runner = Runner(
            app=fast_app,
            session_service=main_runner.session_service,
            memory_service=main_runner.memory_service,
        )
    return _fast_path_runner


async def _ensure_session(runner: Runner, user_id: str, session_id: str | None):
    if session_id is not None:
        existing = await runner.session_service.get_session(
            app_name=app.name, user_id=user_id, session_id=session_id
        )
        if existing is not None:
            return existing
    return await runner.session_service.create_session(
        app_name=app.name, user_id=user_id, session_id=session_id
    )


async def _drive(
    runner: Runner,
    user_id: str,
    session_id: str,
    content: types.Content,
    *,
    is_fast_path: bool = False,
) -> RunResult:
    final_text: str | None = None
    pending: PendingClarification | None = None

    async for event in runner.run_async(
        user_id=user_id, session_id=session_id, new_message=content
    ):
        for fc in event.get_function_calls() or []:
            if fc.name == REQUEST_INPUT_FUNCTION_CALL_NAME:
                pending = PendingClarification(
                    call_id=fc.id,
                    call_name=fc.name,
                    question=(fc.args or {}).get("message", ""),
                    is_fast_path=is_fast_path,
                )
            elif fc.name == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME:
                hint = (fc.args or {}).get("toolConfirmation", {}).get("hint", "")
                pending = PendingClarification(
                    call_id=fc.id,
                    call_name=fc.name,
                    question=f"{hint} Proceed? (yes/no)".strip(),
                    is_fast_path=is_fast_path,
                )
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(part.text or "" for part in event.content.parts)

    if pending is not None:
        return RunResult(pending=pending)
    if final_text is None:
        raise RuntimeError("Run ended with no final response text and no pending question.")

    # Only a finished turn (not a paused clarification) goes to memory —
    # otherwise "like last time" could recall a half-answered request.
    if runner.memory_service is not None:
        session = await runner.session_service.get_session(
            app_name=app.name, user_id=user_id, session_id=session_id
        )
        if session is not None:
            await runner.memory_service.add_session_to_memory(session)

    return RunResult(final_text=final_text)


async def run_text(
    text: str, *, user_id: str = "local", session_id: str | None = None
) -> RunResult:
    """Sends one user message to the app. Returns a RunResult: either
    `.final_text` (done) or `.pending` (the clarifier is waiting for an
    answer — call resume_with_answer to continue).

    Phase 19: a request matching is_fast_path_request routes straight to
    a bare executor LlmAgent instead of the full context_gatherer ->
    clarifier -> reprompter -> executor chain -- that chain exists to
    craft a *prompt*, which a bare "open Spotify" was never asking for.
    """
    global _checked_credentials
    if not _checked_credentials:
        check_credentials(load_settings().model)
        _checked_credentials = True

    fast_path = is_fast_path_request(text)
    runner = _get_fast_path_runner() if fast_path else _get_runner()
    session = await _ensure_session(runner, user_id, session_id)
    content = types.Content(role="user", parts=[types.Part.from_text(text=text)])
    return await _drive(runner, user_id, session.id, content, is_fast_path=fast_path)


_AFFIRMATIVE_ANSWERS = frozenset(
    {"yes", "y", "yeah", "yep", "sure", "ok", "okay", "confirm", "confirmed", "proceed", "approve"}
)


def _parse_confirmation_answer(answer: str) -> bool:
    """Interprets a free-text answer as yes/no for a confirmation-type
    pause -- the user's reply (typed or voice-transcribed) is still plain
    text either way, same as a clarifying-question answer, so this is the
    one place that turns it into the bool adk_request_confirmation's
    response actually expects.

    Checks only the first word ("yes, go ahead" / "yes please"), not the
    whole string verbatim -- a real spoken "yes" rarely arrives alone."""
    words = answer.strip().lower().split()
    return bool(words) and words[0].strip(",.!") in _AFFIRMATIVE_ANSWERS


async def resume_with_answer(
    answer: str, pending: PendingClarification, *, user_id: str = "local", session_id: str
) -> RunResult:
    """Resumes a paused run (from a prior RunResult.pending) with the
    user's answer -- either to the clarifier's clarifying question, or to
    the executor's pre-action confirmation prompt, depending on
    pending.call_name (see PendingClarification).

    Resumes against the SAME runner that originally paused
    (pending.is_fast_path) -- the full pipeline's SequentialAgent never
    ran a fast-path turn at all, so resuming against it instead would
    have nothing to resume into.
    """
    runner = _get_fast_path_runner() if pending.is_fast_path else _get_runner()
    if pending.call_name == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME:
        response = {"confirmed": _parse_confirmation_answer(answer)}
    else:
        response = {"result": answer}
    content = types.Content(
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id=pending.call_id, name=pending.call_name, response=response
                )
            )
        ]
    )
    return await _drive(runner, user_id, session_id, content, is_fast_path=pending.is_fast_path)
