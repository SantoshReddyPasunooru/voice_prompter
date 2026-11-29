"""Live tests for the full context_gatherer -> reprompter pipeline,
through the real App (voice_prompter.runner.run_text) rather than a
standalone pipeline — this is what actually caught the ATR
false-positive regression (see plugins.py) during manual testing.
"""

from __future__ import annotations

import os

import pytest
from google.adk.apps import App, ResumabilityConfig
from google.adk.runners import InMemoryRunner
from google.genai import types

from voice_prompter.agents.context_gatherer import build_context_gatherer
from voice_prompter.agents.pipeline import build_pipeline
from voice_prompter.cli import _message_with_root
from voice_prompter.runner import run_text
from voice_prompter.tools.safety import AllowList

pytestmark = pytest.mark.live


@pytest.mark.skipif(os.environ.get("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to run")
async def test_live_pipeline_references_real_code_and_is_not_atr_blocked():
    # Runs against voice_prompter's own real source — this exact request
    # used to be blocked by the unscoped AtrGuardrailPlugin as "Credential
    # File Theft from Agent Environment" purely because context_gatherer
    # quoted check_credentials' real code, which happens to mention env
    # vars and API keys. See plugins.py for the fix.
    #
    # This is also Phase 6's "Done when" acceptance case: a clear, specific
    # request (file + function both named) should go through with no
    # clarifying question at all.
    result = await run_text(
        "Add a docstring to the check_credentials function in config.py.",
        session_id="test-pipeline-live-credentials",
    )
    assert result.pending is None, f"unexpected clarifying question: {result.pending}"
    assert "check_credentials" in result.final_text
    assert "blocked by atr" not in result.final_text.lower()


@pytest.mark.skipif(os.environ.get("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to run")
async def test_live_pipeline_followup_reuses_session_history():
    session_id = "test-pipeline-live-followup"
    first = await run_text(
        "Add a docstring to the resolve_model function in config.py.", session_id=session_id
    )
    assert first.pending is None, f"unexpected clarifying question: {first.pending}"

    second = await run_text("Make it shorter.", session_id=session_id)
    assert second.pending is None, f"unexpected clarifying question: {second.pending}"
    # The follow-up alone ("make it shorter") has no subject of its own --
    # a correct reply can only name resolve_model by recalling session
    # history from the first turn.
    assert "resolve_model" in second.final_text


@pytest.mark.skipif(os.environ.get("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to run")
async def test_live_message_with_root_lets_model_find_the_right_directory(tmp_path):
    """Regression test: cli.py used to send the raw request with no mention
    of the allowed root's path, leaving the model to guess a path when
    calling get_project_tree_tool/search_files_tool — which only
    coincidentally worked when the root happened to be the current
    directory. Caught live via `voice-prompter --root ~/Desktop/mind-map`,
    which failed with a SafetyError before this fix."""
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\n')
    (tmp_path / "widget.py").write_text("def render():\n    return '<div>widget</div>'\n")

    allow_list = AllowList.from_paths([str(tmp_path)])
    agent = build_context_gatherer("gemini-3.1-flash-lite", allow_list)
    app = App(
        name="test_message_with_root",
        root_agent=agent,
        resumability_config=ResumabilityConfig(is_resumable=True),
    )
    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(app_name=app.name, user_id="t")

    message = _message_with_root("add a docstring to render in widget.py", str(tmp_path))
    content = types.Content(role="user", parts=[types.Part.from_text(text=message)])

    final_text = None
    async for event in runner.run_async(user_id="t", session_id=session.id, new_message=content):
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(p.text or "" for p in event.content.parts)

    assert final_text is not None
    assert "safetyerror" not in final_text.lower()
    assert "widget" in final_text.lower()


@pytest.mark.skipif(os.environ.get("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to run")
async def test_live_clarifier_asks_when_two_auth_services_exist_and_resume_works(tmp_path):
    """Phase 6's other 'Done when' acceptance case: "fix the login bug" in
    a repo with two plausible auth services should trigger exactly one
    clarifying question offering both as options; answering it should
    resume the run, and the answer should show up in the final prompt."""
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\n')
    (tmp_path / "auth_service.py").write_text(
        "def login(username, password):\n    return check_password(username, password)\n"
    )
    (tmp_path / "legacy_auth.py").write_text(
        "def login(username, password):\n    return old_check(username, password)\n"
    )

    allow_list = AllowList.from_paths([str(tmp_path)])
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, clarification_mode="auto")
    app = App(
        name="test_clarifier_live",
        root_agent=pipeline,
        resumability_config=ResumabilityConfig(is_resumable=True),
    )
    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(app_name=app.name, user_id="t")

    message = _message_with_root("fix the login bug in my auth service", str(tmp_path))
    content = types.Content(role="user", parts=[types.Part.from_text(text=message)])

    pending_id = None
    pending_name = None
    question = None
    final_text = None
    async for event in runner.run_async(user_id="t", session_id=session.id, new_message=content):
        for fc in event.get_function_calls() or []:
            if fc.name == "adk_request_input":
                pending_id, pending_name = fc.id, fc.name
                question = (fc.args or {}).get("message", "")
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(p.text or "" for p in event.content.parts)

    assert pending_id is not None, f"expected a clarifying question; got final_text={final_text!r}"
    assert "auth_service" in question
    assert "legacy_auth" in question

    resume_content = types.Content(
        parts=[
            types.Part(
                function_response=types.FunctionResponse(
                    id=pending_id,
                    name=pending_name,
                    response={"result": "the first one, auth_service.py"},
                )
            )
        ]
    )

    final_text = None
    async for event in runner.run_async(
        user_id="t", session_id=session.id, new_message=resume_content
    ):
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(p.text or "" for p in event.content.parts)

    assert final_text is not None
    assert "auth_service" in final_text


@pytest.mark.skipif(os.environ.get("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to run")
async def test_live_memory_recalls_prior_session_content_not_derivable_from_files():
    """Phase 7's cross-session-memory 'Done when' scenario: content from an
    earlier session, with no relation to any project file, should be
    recallable in a brand new session via "like last time" — only possible
    through add_session_to_memory/load_memory/preload_memory, not from
    anything context_gatherer could read off disk. Deliberately silly,
    project-file-independent content (a pirate parrot) rules out the
    reprompter "recalling" it by coincidentally reading a matching file.

    Uses a unique user_id, not the "local" default the real CLI always
    uses: SqliteMemoryService scopes memory by user_id (not session_id —
    correctly, since "like last time" is meant to span sessions for the
    same user), so this test previously collided with whatever the
    developer had most recently done through the real CLI under "local"
    and asserted on the wrong recalled content."""
    import uuid

    from voice_prompter.runner import run_text

    user_id = f"test-memory-{uuid.uuid4()}"

    first = await run_text(
        "write a short, funny prompt-writing request about training a pirate "
        "parrot to code in Python",
        user_id=user_id,
        session_id="test-memory-live-a",
    )
    assert first.pending is None

    second = await run_text(
        "what did I ask you to write about last time? just tell me briefly, "
        "do not write a new prompt",
        user_id=user_id,
        session_id="test-memory-live-b",
    )
    assert second.pending is None
    assert "parrot" in second.final_text.lower()
