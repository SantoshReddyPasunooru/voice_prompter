"""Offline tests for runner.py's pause/resume logic (_drive, PendingClarification,
RunResult), using real google.adk.events.Event objects fed through a fake
runner — not a real LLM call. This isolates the pure event-scanning logic
from the full tool-calling machinery, which is instead covered by live
tests in test_pipeline_live.py (the real request_input tool's pause/resume
mechanics were independently confirmed working against the real API
before any of this code was written).
"""

from __future__ import annotations

import pytest
from google.adk.events.event import Event
from google.genai import types

from voice_prompter.runner import (
    PendingClarification,
    RunResult,
    _drive,
    _parse_confirmation_answer,
)


class _FakeRunner:
    def __init__(self, events: list[Event], *, memory_service=None, session_service=None) -> None:
        self._events = events
        self.memory_service = memory_service
        self.session_service = session_service
        self.new_messages: list[types.Content] = []

    async def run_async(self, *, new_message=None, **_kwargs):
        self.new_messages.append(new_message)
        for event in self._events:
            yield event


class _FakeSessionService:
    def __init__(self, session) -> None:
        self._session = session

    async def get_session(self, **_kwargs):
        return self._session


class _FakeMemoryService:
    def __init__(self) -> None:
        self.added_sessions = []

    async def add_session_to_memory(self, session) -> None:
        self.added_sessions.append(session)


def _text_event(text: str) -> Event:
    return Event(
        author="agent",
        content=types.Content(role="model", parts=[types.Part.from_text(text=text)]),
    )


def _pending_input_event(message: str, call_id: str = "call-1") -> Event:
    return Event(
        author="clarifier",
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name="adk_request_input",
                        args={"message": message, "response_schema": {"type": "string"}},
                        id=call_id,
                    )
                )
            ],
        ),
        long_running_tool_ids={call_id},
    )


def _pending_confirmation_event(hint: str, call_id: str = "call-1") -> Event:
    # Shape live-verified against the real API: ADK's ComputerUseTool pauses
    # on this call instead of request_input when the model itself tags a
    # computer-use action with safety_decision: require_confirmation.
    return Event(
        author="executor",
        content=types.Content(
            role="model",
            parts=[
                types.Part(
                    function_call=types.FunctionCall(
                        name="adk_request_confirmation",
                        args={
                            "originalFunctionCall": {
                                "id": "orig-1",
                                "name": "click",
                                "args": {"x": 1, "y": 2},
                            },
                            "toolConfirmation": {"hint": hint, "confirmed": False},
                        },
                        id=call_id,
                    )
                )
            ],
        ),
        long_running_tool_ids={call_id},
    )


def _dummy_content() -> types.Content:
    return types.Content(role="user", parts=[types.Part.from_text(text="hi")])


async def test_drive_returns_final_text_when_no_pause():
    runner = _FakeRunner([_text_event("the final answer")])
    result = await _drive(runner, "u", "s", _dummy_content())
    assert result == RunResult(final_text="the final answer")


async def test_drive_returns_pending_when_request_input_called():
    runner = _FakeRunner([_pending_input_event("pick a or b", call_id="call-42")])
    result = await _drive(runner, "u", "s", _dummy_content())
    assert result.final_text is None
    assert result.pending == PendingClarification(
        call_id="call-42", call_name="adk_request_input", question="pick a or b"
    )


async def test_drive_propagates_is_fast_path_onto_the_pending_object():
    runner = _FakeRunner([_pending_input_event("pick a or b", call_id="call-42")])
    result = await _drive(runner, "u", "s", _dummy_content(), is_fast_path=True)
    assert result.pending.is_fast_path is True


async def test_drive_pending_takes_priority_even_with_trailing_final_text():
    # A real run emits intermediate events (e.g. context_gatherer's own
    # final response) before the clarifier's pause — pending must win
    # regardless of event order.
    runner = _FakeRunner(
        [
            _text_event("context_gatherer's own output"),
            _pending_input_event("which file?", call_id="call-7"),
        ]
    )
    result = await _drive(runner, "u", "s", _dummy_content())
    assert result.pending is not None
    assert result.pending.call_id == "call-7"
    assert result.final_text is None


async def test_drive_returns_pending_when_request_confirmation_called():
    runner = _FakeRunner(
        [_pending_confirmation_event("this deletes the account", call_id="call-9")]
    )
    result = await _drive(runner, "u", "s", _dummy_content())
    assert result.final_text is None
    assert result.pending == PendingClarification(
        call_id="call-9",
        call_name="adk_request_confirmation",
        question="this deletes the account Proceed? (yes/no)",
    )


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("yes", True),
        ("Yes", True),
        ("  Y  ", True),
        ("proceed", True),
        ("confirmed", True),
        ("no", False),
        ("nope", False),
        ("cancel that", False),
        ("", False),
    ],
)
def test_parse_confirmation_answer(answer, expected):
    assert _parse_confirmation_answer(answer) is expected


async def test_drive_raises_when_nothing_final_and_nothing_pending():
    runner = _FakeRunner([])
    try:
        await _drive(runner, "u", "s", _dummy_content())
        raise AssertionError("expected RuntimeError")
    except RuntimeError as exc:
        assert "no final response" in str(exc).lower()


async def test_drive_adds_finished_session_to_memory_when_memory_service_set():
    memory_service = _FakeMemoryService()
    session_service = _FakeSessionService(session="the-session-object")
    runner = _FakeRunner(
        [_text_event("the final answer")],
        memory_service=memory_service,
        session_service=session_service,
    )
    result = await _drive(runner, "u", "s", _dummy_content())
    assert result == RunResult(final_text="the final answer")
    assert memory_service.added_sessions == ["the-session-object"]


async def test_drive_does_not_add_to_memory_when_paused_for_clarification():
    memory_service = _FakeMemoryService()
    session_service = _FakeSessionService(session="the-session-object")
    runner = _FakeRunner(
        [_pending_input_event("pick a or b")],
        memory_service=memory_service,
        session_service=session_service,
    )
    result = await _drive(runner, "u", "s", _dummy_content())
    assert result.pending is not None
    assert memory_service.added_sessions == []


async def test_resume_with_answer_sends_free_text_result_for_request_input(monkeypatch):
    import voice_prompter.runner as runner_module

    fake = _FakeRunner([_text_event("done")])
    monkeypatch.setattr(runner_module, "_get_runner", lambda: fake)

    pending = PendingClarification(call_id="c1", call_name="adk_request_input", question="q?")
    await runner_module.resume_with_answer(
        "use the Chrome tab", pending, user_id="u", session_id="s"
    )

    sent = fake.new_messages[0]
    fr = sent.parts[0].function_response
    assert fr.id == "c1"
    assert fr.name == "adk_request_input"
    assert fr.response == {"result": "use the Chrome tab"}


async def test_resume_with_answer_sends_confirmed_bool_for_request_confirmation(monkeypatch):
    import voice_prompter.runner as runner_module

    fake = _FakeRunner([_text_event("done")])
    monkeypatch.setattr(runner_module, "_get_runner", lambda: fake)

    pending = PendingClarification(
        call_id="c2", call_name="adk_request_confirmation", question="delete it? (yes/no)"
    )
    await runner_module.resume_with_answer("yes, go ahead", pending, user_id="u", session_id="s")

    sent = fake.new_messages[0]
    fr = sent.parts[0].function_response
    assert fr.id == "c2"
    assert fr.name == "adk_request_confirmation"
    assert fr.response == {"confirmed": True}


async def test_resume_with_answer_uses_the_full_pipeline_runner_by_default(monkeypatch):
    import voice_prompter.runner as runner_module

    full_pipeline_runner = _FakeRunner([_text_event("done")])
    fast_path_runner = _FakeRunner([_text_event("done")])
    monkeypatch.setattr(runner_module, "_get_runner", lambda: full_pipeline_runner)
    monkeypatch.setattr(runner_module, "_get_fast_path_runner", lambda: fast_path_runner)

    pending = PendingClarification(call_id="c1", call_name="adk_request_input", question="q?")
    await runner_module.resume_with_answer("an answer", pending, user_id="u", session_id="s")

    assert len(full_pipeline_runner.new_messages) == 1
    assert len(fast_path_runner.new_messages) == 0


async def test_resume_with_answer_uses_the_fast_path_runner_when_pending_says_so(monkeypatch):
    # Phase 19: a pause that happened on the bare executor (no
    # context_gatherer/clarifier/reprompter in its agent tree) must
    # resume against that SAME runner -- the full pipeline's
    # SequentialAgent never ran this turn, so it has nothing to resume
    # into.
    import voice_prompter.runner as runner_module

    full_pipeline_runner = _FakeRunner([_text_event("done")])
    fast_path_runner = _FakeRunner([_text_event("done")])
    monkeypatch.setattr(runner_module, "_get_runner", lambda: full_pipeline_runner)
    monkeypatch.setattr(runner_module, "_get_fast_path_runner", lambda: fast_path_runner)

    pending = PendingClarification(
        call_id="c3",
        call_name="adk_request_confirmation",
        question="open it? (yes/no)",
        is_fast_path=True,
    )
    await runner_module.resume_with_answer("yes", pending, user_id="u", session_id="s")

    assert len(fast_path_runner.new_messages) == 1
    assert len(full_pipeline_runner.new_messages) == 0


def test_run_result_dataclasses_are_frozen():
    result = RunResult(final_text="x")
    try:
        result.final_text = "y"
        raise AssertionError("expected to be frozen")
    except AttributeError:
        pass

    pending = PendingClarification(call_id="a", call_name="b", question="c")
    try:
        pending.call_id = "z"
        raise AssertionError("expected to be frozen")
    except AttributeError:
        pass
