from collections.abc import AsyncGenerator

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types


class StubLlm(BaseLlm):
    """Returns a fixed reply, no network calls."""

    reply_text: str = "stub reply"

    async def generate_content_async(
        self, llm_request, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part.from_text(text=self.reply_text)]),
            partial=False,
        )


@pytest.fixture
def stubbed_runner(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")

    from voice_prompter import agent, runner

    agent.root_agent.model = StubLlm(model="stub")
    runner._runner = None
    runner._checked_credentials = False
    yield runner


async def test_run_text_returns_stub_reply(stubbed_runner):
    reply = await stubbed_runner.run_text("hello")
    assert reply == "stub reply"


async def test_run_text_reuses_session_history(stubbed_runner):
    session_id = "fixed-session"
    await stubbed_runner.run_text("first turn", session_id=session_id)
    await stubbed_runner.run_text("second turn", session_id=session_id)

    runner_instance = stubbed_runner._get_runner()
    session = await runner_instance.session_service.get_session(
        app_name=stubbed_runner.app.name, user_id="local", session_id=session_id
    )
    user_texts = [
        part.text
        for event in session.events
        for part in (event.content.parts if event.content else [])
        if event.author == "user" and part.text
    ]
    assert user_texts == ["first turn", "second turn"]
