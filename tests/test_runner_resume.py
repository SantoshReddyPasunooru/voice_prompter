"""Offline tests for runner.py's pause/resume logic (_drive, PendingClarification,
RunResult), using real google.adk.events.Event objects fed through a fake
runner — not a real LLM call. This isolates the pure event-scanning logic
from the full tool-calling machinery, which is instead covered by live
tests in test_pipeline_live.py (the real request_input tool's pause/resume
mechanics were independently confirmed working against the real API
before any of this code was written).
"""

from __future__ import annotations

from google.adk.events.event import Event
from google.genai import types

from voice_prompter.runner import PendingClarification, RunResult, _drive


class _FakeRunner:
    def __init__(self, events: list[Event], *, memory_service=None, session_service=None) -> None:
        self._events = events
        self.memory_service = memory_service
        self.session_service = session_service

    async def run_async(self, **_kwargs):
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
