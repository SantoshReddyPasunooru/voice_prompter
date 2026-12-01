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

Phase 20 ("Performance" -> item A, stage-progress feedback): run_text/
resume_with_answer take an optional `on_stage` callback, invoked once
per pipeline stage the instant its FIRST event of this turn arrives
(including an early tool-call event, not just its final response --
whichever comes first is the earliest honest signal that stage is
active). This lets a caller (server.py) replace one static "thinking"
indicator with live stage names, without any token-level streaming --
see RunResult.final_text_source below for the related item B fix this
pairs with.

Phase 21 ("UI modes", the Action/Prompt mode toggle): run_text's `mode`
parameter ("action" | "prompt" | None) is an explicit, per-turn override
on top of the existing is_fast_path_request auto-detection -- "action"
forces ANY text through the Phase 19 fast-path runner (not just
heuristic-matched phrasing), "prompt" forces the full pipeline through a
THIRD runner (_get_prompt_only_runner) that has no executor stage at
all, so an explicit "just write me the prompt" request can never slip
into a real action even for an obviously action-shaped request. None
(the slider's neutral/auto position) reproduces today's existing
behavior unchanged. PendingClarification's `is_fast_path: bool` became
`runner_kind: str` (one of "main"/"fast_path"/"prompt_only") to name all
three possible origins a pause can resume into, not just two.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from google.adk.apps import App, ResumabilityConfig
from google.adk.apps._configs import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.memory import SqliteMemoryService
from google.adk.plugins import ReflectAndRetryToolPlugin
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
from voice_prompter.agents.pipeline import build_pipeline
from voice_prompter.agents.reprompter import DEFAULT_MODE
from voice_prompter.config import check_credentials, load_settings, resolve_llm
from voice_prompter.fast_path import is_fast_path_request
from voice_prompter.plugins import ScopedAtrGuardrailPlugin
from voice_prompter.small_talk import try_small_talk_reply
from voice_prompter.tools.safety import AllowList

DEFAULT_SESSION_DB_PATH = load_settings().project_root / ".adk" / "session.db"
DEFAULT_MEMORY_DB_PATH = load_settings().project_root / ".adk" / "memory.db"

_runner: Runner | None = None
_fast_path_runner: Runner | None = None
_prompt_only_runner: Runner | None = None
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
    runner_kind: str = "main"
    """Which of the three possible Runners this pause happened on --
    "main" (the full pipeline), "fast_path" (Phase 19's bare executor,
    no context_gatherer/clarifier/reprompter), or "prompt_only" (Phase
    21's full pipeline with no executor stage at all). resume_with_answer
    needs this to resume against the SAME root agent that actually
    paused, not a different one that never ran this turn at all."""


@dataclass(frozen=True)
class RunResult:
    """Either a finished run (final_text set) or one paused for a
    clarifying question (pending set) — never both."""

    final_text: str | None = None
    pending: PendingClarification | None = None
    final_text_source: str | None = None
    """The name of the agent whose event produced final_text (e.g.
    "reprompter" or "executor") — None when pending is set instead.
    Phase 20 item B: server.py used to speak/clipboard-copy EVERY
    finished turn the same way (a fixed "copied to clipboard" phrase),
    even when final_text was actually the executor's own plain-English
    report of a real action it just took ("I've opened TextEdit for
    you") — wrong and misleading for that case. This field lets the
    caller tell the two apart without guessing from the text itself."""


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


def _get_prompt_only_runner() -> Runner:
    """Phase 21 ("UI modes"): a SEPARATE Runner wrapping the full
    context_gatherer -> [clarifier] -> reprompter pipeline with NO
    executor stage at all -- not just gated off per-request (Gate 2
    already does that), but structurally absent, so an explicit "just
    write me a prompt" request can never slip into a real action even
    for something that reads as an obvious one ("open Chrome"). Built
    with computer_use_enabled=False, bash_tool_enabled=False regardless
    of this process's real settings -- everything else (model,
    clarification_mode, context sources, memory) matches agent.py's own
    `app` construction exactly, duplicated here rather than factored out
    since _get_fast_path_runner already established that local
    construction, not a shared helper, is this module's own pattern for
    a second/third Runner variant. Shares the main runner's
    session_service/memory_service and App name, same reasoning as
    _get_fast_path_runner above."""
    global _prompt_only_runner
    if _prompt_only_runner is None:
        main_runner = _get_runner()
        settings = load_settings()
        allow_list = AllowList.from_paths(list(settings.context_roots))
        pipeline = build_pipeline(
            settings.model,
            allow_list,
            mode=DEFAULT_MODE,
            clarification_mode=settings.clarification_mode,
            clarifier_style=settings.clarifier_style,
            browser_enabled=settings.browser_enabled,
            browser_deny_list=settings.browser_deny_list,
            notes_enabled=settings.notes_enabled,
            github_enabled=settings.integrations["github"],
            google_search_enabled=settings.integrations["google_search"],
            computer_use_enabled=False,
            bash_tool_enabled=False,
            memory_enabled=settings.memory_enabled,
        )
        prompt_only_app = App(
            name=app.name,
            root_agent=pipeline,
            resumability_config=ResumabilityConfig(is_resumable=True),
            plugins=[ScopedAtrGuardrailPlugin(), ReflectAndRetryToolPlugin()],
            events_compaction_config=EventsCompactionConfig(
                summarizer=LlmEventSummarizer(llm=resolve_llm(settings.model)),
                token_threshold=8000,
                event_retention_size=6,
            ),
        )
        _prompt_only_runner = Runner(
            app=prompt_only_app,
            session_service=main_runner.session_service,
            memory_service=main_runner.memory_service,
        )
    return _prompt_only_runner


def _get_runner_for_kind(kind: str) -> Runner:
    """Dispatches by runner_kind -- deliberately NOT a module-level dict
    of function references built once at import time: that would freeze
    in the ORIGINAL _get_runner/_get_fast_path_runner/_get_prompt_only_runner
    objects, which tests monkeypatch by reassigning the module attribute
    (monkeypatch.setattr(runner_module, "_get_runner", fake)) -- a frozen
    dict would never see that replacement. Bare-name calls inside a
    function body are looked up fresh from this module's own globals on
    every call, which does honor monkeypatching correctly."""
    if kind == "fast_path":
        return _get_fast_path_runner()
    if kind == "prompt_only":
        return _get_prompt_only_runner()
    return _get_runner()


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
    runner_kind: str = "main",
    on_stage: Callable[[str], Awaitable[None]] | None = None,
) -> RunResult:
    final_text: str | None = None
    final_text_source: str | None = None
    pending: PendingClarification | None = None
    seen_stages: set[str] = set()
    # Live-verified bug: Gate 2 (agents/executor.py's _gate_or_reset_executor)
    # short-circuits with NO tool call at all when no action is needed,
    # returning the reprompter's final_prompt UNCHANGED as its own event --
    # which ADK still authors as "executor", indistinguishable from a
    # genuine action by author name alone. A real action always makes at
    # least one tool call first; this tracks that so the pass-through case
    # doesn't get misattributed below.
    executor_made_a_tool_call = False

    async for event in runner.run_async(
        user_id=user_id, session_id=session_id, new_message=content
    ):
        if (
            on_stage is not None
            and event.author
            and event.author != "user"
            and event.author not in seen_stages
        ):
            seen_stages.add(event.author)
            await on_stage(event.author)
        function_calls = event.get_function_calls() or []
        if event.author == "executor" and function_calls:
            executor_made_a_tool_call = True
        for fc in function_calls:
            if fc.name == REQUEST_INPUT_FUNCTION_CALL_NAME:
                pending = PendingClarification(
                    call_id=fc.id,
                    call_name=fc.name,
                    question=(fc.args or {}).get("message", ""),
                    runner_kind=runner_kind,
                )
            elif fc.name == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME:
                hint = (fc.args or {}).get("toolConfirmation", {}).get("hint", "")
                pending = PendingClarification(
                    call_id=fc.id,
                    call_name=fc.name,
                    question=f"{hint} Proceed? (yes/no)".strip(),
                    runner_kind=runner_kind,
                )
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(part.text or "" for part in event.content.parts)
            if event.author == "executor" and not executor_made_a_tool_call:
                # Gate 2's pass-through -- this text is the reprompter's
                # own final_prompt, verbatim. Leave final_text_source as
                # whatever it already was (the reprompter's own final
                # event, captured just before this one in the same turn)
                # rather than overwriting it with "executor".
                pass
            else:
                final_text_source = event.author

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

    return RunResult(final_text=final_text, final_text_source=final_text_source)


def _resolve_runner_kind(text: str, mode: str | None) -> str:
    """Phase 21: `mode` ("action" | "prompt" | None, the UI slider's
    current position) is an explicit override on top of Phase 19's
    existing auto-detection -- None (the slider's neutral/auto position)
    reproduces today's behavior exactly; "action"/"prompt" force a
    specific runner regardless of phrasing."""
    if mode == "action":
        return "fast_path"
    if mode == "prompt":
        return "prompt_only"
    return "fast_path" if is_fast_path_request(text) else "main"


async def run_text(
    text: str,
    *,
    user_id: str = "local",
    session_id: str | None = None,
    on_stage: Callable[[str], Awaitable[None]] | None = None,
    mode: str | None = None,
) -> RunResult:
    """Sends one user message to the app. Returns a RunResult: either
    `.final_text` (done) or `.pending` (the clarifier is waiting for an
    answer — call resume_with_answer to continue).

    Phase 19: a request matching is_fast_path_request routes straight to
    a bare executor LlmAgent instead of the full context_gatherer ->
    clarifier -> reprompter -> executor chain -- that chain exists to
    craft a *prompt*, which a bare "open Spotify" was never asking for.

    Phase 22: small_talk.try_small_talk_reply gets first look, ahead of
    the full pipeline entirely, when mode is Auto (None) and the Phase
    19 heuristic hasn't already claimed this as an action -- "can you
    hear me?" doesn't need context_gatherer either, for the same reason
    "open Spotify" doesn't need it. No runner/session touched at all for
    a small-talk reply; see RunResult.final_text_source == "small_talk".

    on_stage: see module docstring (Phase 20 item A).
    mode: see module docstring and _resolve_runner_kind (Phase 21).
    """
    global _checked_credentials
    if not _checked_credentials:
        check_credentials(load_settings().model)
        _checked_credentials = True

    if mode is None and not is_fast_path_request(text):
        small_talk_reply = await try_small_talk_reply(text)
        if small_talk_reply is not None:
            return RunResult(final_text=small_talk_reply, final_text_source="small_talk")

    runner_kind = _resolve_runner_kind(text, mode)
    runner = _get_runner_for_kind(runner_kind)
    session = await _ensure_session(runner, user_id, session_id)
    content = types.Content(role="user", parts=[types.Part.from_text(text=text)])
    return await _drive(
        runner, user_id, session.id, content, runner_kind=runner_kind, on_stage=on_stage
    )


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
    answer: str,
    pending: PendingClarification,
    *,
    user_id: str = "local",
    session_id: str,
    on_stage: Callable[[str], Awaitable[None]] | None = None,
) -> RunResult:
    """Resumes a paused run (from a prior RunResult.pending) with the
    user's answer -- either to the clarifier's clarifying question, or to
    the executor's pre-action confirmation prompt, depending on
    pending.call_name (see PendingClarification).

    Resumes against the SAME runner that originally paused
    (pending.runner_kind) -- a runner that never ran this turn at all
    (e.g. the full pipeline, when the pause actually happened on Phase
    19's fast-path runner or Phase 21's prompt-only runner) has nothing
    to resume into. Deliberately ignores whatever the UI mode slider is
    currently set to -- a pause is already anchored to wherever it
    actually paused, not wherever the slider happens to point now.

    on_stage: see module docstring (Phase 20 item A).
    """
    runner = _get_runner_for_kind(pending.runner_kind)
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
    return await _drive(
        runner,
        user_id,
        session_id,
        content,
        runner_kind=pending.runner_kind,
        on_stage=on_stage,
    )
