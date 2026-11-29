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
    reply = await run_text(
        "Add a docstring to the check_credentials function in config.py.",
        session_id="test-pipeline-live-credentials",
    )
    assert "check_credentials" in reply
    assert "blocked by atr" not in reply.lower()


@pytest.mark.skipif(os.environ.get("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to run")
async def test_live_pipeline_followup_reuses_session_history():
    session_id = "test-pipeline-live-followup"
    await run_text(
        "Add a docstring to the resolve_model function in config.py.", session_id=session_id
    )
    followup = await run_text("Make it shorter.", session_id=session_id)
    # The follow-up alone ("make it shorter") has no subject of its own --
    # a correct reply can only name resolve_model by recalling session
    # history from the first turn.
    assert "resolve_model" in followup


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
