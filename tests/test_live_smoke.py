import os

import pytest

from voice_prompter.runner import run_text

pytestmark = pytest.mark.live


@pytest.mark.skipif(os.environ.get("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to run")
async def test_live_model_replies():
    reply = await run_text("Reply with the word OK.")
    assert reply.strip()
