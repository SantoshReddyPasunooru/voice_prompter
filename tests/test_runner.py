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
def stubbed_runner(monkeypatch, tmp_path):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")

    from voice_prompter import agent, runner

    # root_agent is now the context_gatherer -> clarifier -> reprompter
    # pipeline (Phases 5-6); every sub-agent needs stubbing so no real
    # network call happens. monkeypatch.setattr (not plain assignment) so
    # this is restored after the test — these are the same shared
    # singletons live tests use, and a leaked stub would make a "live"
    # test silently pass against fake data instead of ever hitting the
    # real API. None of these stub calls make a tool call (request_input
    # included), so the pipeline always finishes with a final reply —
    # these tests never exercise the pending-clarification path.
    monkeypatch.setattr(agent.context_gatherer, "model", StubLlm(model="stub"))
    if agent.clarifier is not None:
        monkeypatch.setattr(agent.clarifier, "model", StubLlm(model="stub"))
    monkeypatch.setattr(agent.reprompter, "model", StubLlm(model="stub"))
    # None unless computer_use/bash_tool is enabled in this project's own
    # voice_prompter.toml -- present in this repo's real config, so this
    # must be stubbed too, or a "stubbed" run still makes a real API call
    # once it reaches the executor stage.
    if agent.executor is not None:
        monkeypatch.setattr(agent.executor, "model", StubLlm(model="stub"))
    # Use a throwaway session DB so tests never write into the real
    # project's .adk/session.db.
    monkeypatch.setattr(runner, "DEFAULT_SESSION_DB_PATH", tmp_path / "test_session.db")
    runner._runner = None
    runner._checked_credentials = False
    yield runner


async def test_run_text_returns_stub_reply(stubbed_runner):
    result = await stubbed_runner.run_text("hello")
    assert result.pending is None
    assert result.final_text == "stub reply"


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


def test_stub_model_is_restored_after_the_fixture(stubbed_runner):
    """Regression test: stubbed_runner used to mutate the shared
    agent.context_gatherer/reprompter singletons with plain assignment,
    never restoring them — a leaked StubLlm would make a later "live" test
    silently run against fake data instead of the real API. This test's
    own body doesn't matter; what matters is the assertion that runs
    after it, once monkeypatch has torn the fixture down."""


def test_stub_model_was_actually_restored():
    from voice_prompter import agent

    assert not isinstance(agent.context_gatherer.model, StubLlm)
    if agent.clarifier is not None:
        assert not isinstance(agent.clarifier.model, StubLlm)
    assert not isinstance(agent.reprompter.model, StubLlm)
    if agent.executor is not None:
        assert not isinstance(agent.executor.model, StubLlm)
