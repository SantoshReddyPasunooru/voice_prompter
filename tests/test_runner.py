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

    # Phase 22: run_text now tries small_talk.try_small_talk_reply before
    # anything else when mode is None -- a real, un-mocked network call,
    # and "hello"/similar test text is exactly what it would try to
    # answer. Bypassed (always "not small talk") so every existing test
    # here keeps exercising the full/fast-path pipeline it actually means
    # to test, not this unrelated classifier.
    async def fake_try_small_talk_reply(text):
        return None

    monkeypatch.setattr(runner, "try_small_talk_reply", fake_try_small_talk_reply)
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


async def test_run_text_returns_a_small_talk_reply_directly(stubbed_runner, monkeypatch):
    # Phase 22: when try_small_talk_reply has something to say, run_text
    # returns it immediately -- no context_gatherer/clarifier/reprompter
    # pipeline involvement at all (the stubbed pipeline would otherwise
    # always answer "stub reply", so getting the small-talk text back
    # instead proves the pipeline never ran).
    async def fake_reply(text):
        assert text == "can you hear me?"
        return "Yes, I can hear you!"

    monkeypatch.setattr(stubbed_runner, "try_small_talk_reply", fake_reply)
    result = await stubbed_runner.run_text("can you hear me?")
    assert result.pending is None
    assert result.final_text == "Yes, I can hear you!"
    assert result.final_text_source == "small_talk"


async def test_run_text_skips_small_talk_when_mode_is_action(stubbed_fast_path_runner, monkeypatch):
    # An explicit mode overrides auto-detection entirely -- small talk
    # detection must never second-guess a deliberate slider choice.
    # mode="action" routes to the fast-path runner regardless of
    # phrasing, hence that fixture (its own executor model stubbed)
    # rather than plain stubbed_runner.
    async def fake_reply(text):
        return "this should never be returned"

    monkeypatch.setattr(stubbed_fast_path_runner, "try_small_talk_reply", fake_reply)
    result = await stubbed_fast_path_runner.run_text("can you hear me?", mode="action")
    assert result.final_text == "stub reply"


async def test_run_text_skips_small_talk_when_mode_is_prompt(
    stubbed_prompt_only_runner, monkeypatch
):
    # mode="prompt" routes to the prompt-only runner's own separate
    # context_gatherer/clarifier/reprompter instances, hence this
    # fixture rather than plain stubbed_runner.
    async def fake_reply(text):
        return "this should never be returned"

    monkeypatch.setattr(stubbed_prompt_only_runner, "try_small_talk_reply", fake_reply)
    result = await stubbed_prompt_only_runner.run_text("can you hear me?", mode="prompt")
    assert result.final_text == "stub reply"


async def test_run_text_skips_small_talk_when_fast_path_already_matched(
    stubbed_fast_path_runner, monkeypatch
):
    # A "open X" phrasing is already confidently routed by Phase 19's
    # zero-cost heuristic -- no reason to pay for the small-talk
    # classifier call too.
    called = False

    async def fake_reply(text):
        nonlocal called
        called = True
        return "this should never be returned"

    monkeypatch.setattr(stubbed_fast_path_runner, "try_small_talk_reply", fake_reply)
    result = await stubbed_fast_path_runner.run_text("open Spotify")
    assert result.final_text == "stub reply"
    assert called is False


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


@pytest.fixture
def stubbed_fast_path_runner(stubbed_runner, monkeypatch):
    """Phase 19: _get_fast_path_runner() builds its own, SEPARATE
    executor LlmAgent instance (not agent.executor) -- stubbing that one
    too, torn down after the test the same way stubbed_runner tears down
    the main pipeline's stubs."""
    from voice_prompter import runner

    runner._fast_path_runner = None
    fast_runner = runner._get_fast_path_runner()
    monkeypatch.setattr(fast_runner.agent, "model", StubLlm(model="stub"))
    yield stubbed_runner
    runner._fast_path_runner = None


async def test_run_text_routes_a_fast_path_request_to_the_bare_executor(
    stubbed_fast_path_runner,
):
    result = await stubbed_fast_path_runner.run_text("open Spotify")
    assert result.pending is None
    assert result.final_text == "stub reply"


async def test_fast_path_turn_only_runs_the_executor_agent(stubbed_fast_path_runner):
    # Confirms the full pipeline's context_gatherer/clarifier/reprompter
    # never ran for this turn -- only the bare executor agent's name
    # shows up as an event author in session history.
    session_id = "fast-path-session"
    await stubbed_fast_path_runner.run_text("open Spotify", session_id=session_id)

    runner_instance = stubbed_fast_path_runner._get_runner()
    session = await runner_instance.session_service.get_session(
        app_name=stubbed_fast_path_runner.app.name, user_id="local", session_id=session_id
    )
    authors = {event.author for event in session.events if event.author != "user"}
    assert authors == {"executor"}


async def test_run_text_still_uses_the_full_pipeline_for_a_non_fast_path_request(
    stubbed_fast_path_runner,
):
    # A request that doesn't match is_fast_path_request must be
    # completely unaffected by the fast-path runner existing at all.
    result = await stubbed_fast_path_runner.run_text("fix the login bug")
    assert result.pending is None
    assert result.final_text == "stub reply"


@pytest.fixture
def stubbed_prompt_only_runner(stubbed_fast_path_runner, monkeypatch):
    """Phase 21: _get_prompt_only_runner() builds its own, SEPARATE
    context_gatherer/clarifier/reprompter pipeline instance (not
    agent.context_gatherer/etc.) -- stubbing each of its sub-agents too,
    torn down the same way the other fixtures do. stubbed_fast_path_runner
    (and the fixtures it depends on) yield the `voice_prompter.runner`
    module itself -- that's what `stubbed_fast_path_runner` is here."""
    from voice_prompter.agents.pipeline import find_sub_agent, get_sub_agent

    stubbed_fast_path_runner._prompt_only_runner = None
    prompt_only_runner = stubbed_fast_path_runner._get_prompt_only_runner()
    pipeline = prompt_only_runner.agent
    monkeypatch.setattr(get_sub_agent(pipeline, "context_gatherer"), "model", StubLlm(model="stub"))
    clarifier = find_sub_agent(pipeline, "clarifier")
    if clarifier is not None:
        monkeypatch.setattr(clarifier, "model", StubLlm(model="stub"))
    monkeypatch.setattr(get_sub_agent(pipeline, "reprompter"), "model", StubLlm(model="stub"))
    yield stubbed_fast_path_runner
    stubbed_fast_path_runner._prompt_only_runner = None


async def test_prompt_only_runner_has_no_executor_stage(stubbed_prompt_only_runner):
    from voice_prompter.agents.pipeline import find_sub_agent

    pipeline = stubbed_prompt_only_runner._get_prompt_only_runner().agent
    assert find_sub_agent(pipeline, "executor") is None


async def test_run_text_mode_action_forces_the_fast_path_for_any_phrasing(
    stubbed_prompt_only_runner,
):
    # Phase 21: mode="action" must force fast-path routing even for text
    # that is_fast_path_request's own heuristic would never match on its
    # own -- the whole point of an explicit override.
    session_id = "action-mode-session"
    result = await stubbed_prompt_only_runner.run_text(
        "please go ahead and fix the login bug for me", session_id=session_id, mode="action"
    )
    assert result.pending is None
    assert result.final_text == "stub reply"

    runner_instance = stubbed_prompt_only_runner._get_runner()
    session = await runner_instance.session_service.get_session(
        app_name=stubbed_prompt_only_runner.app.name, user_id="local", session_id=session_id
    )
    authors = {event.author for event in session.events if event.author != "user"}
    assert authors == {"executor"}


async def test_run_text_mode_prompt_forces_the_full_pipeline_with_no_executor(
    stubbed_prompt_only_runner,
):
    # Phase 21: mode="prompt" must force the full pipeline even for text
    # that reads as an obvious action -- the executor stage must never
    # run at all for this turn.
    session_id = "prompt-mode-session"
    result = await stubbed_prompt_only_runner.run_text(
        "open Chrome", session_id=session_id, mode="prompt"
    )
    assert result.pending is None
    assert result.final_text == "stub reply"

    runner_instance = stubbed_prompt_only_runner._get_runner()
    session = await runner_instance.session_service.get_session(
        app_name=stubbed_prompt_only_runner.app.name, user_id="local", session_id=session_id
    )
    authors = {event.author for event in session.events if event.author != "user"}
    assert "executor" not in authors
    assert "reprompter" in authors
