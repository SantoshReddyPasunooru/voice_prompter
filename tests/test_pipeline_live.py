"""Live tests for the full context_gatherer -> reprompter pipeline,
through the real App (voice_prompter.runner.run_text) rather than a
standalone pipeline — this is what actually caught the ATR
false-positive regression (see plugins.py) during manual testing.
"""

from __future__ import annotations

import os

import pytest

from voice_prompter.runner import run_text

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
