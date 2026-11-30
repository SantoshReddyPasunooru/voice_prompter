"""Offline tests for server.py's message-routing logic (_handle_connection),
using a fake WebSocket connection -- not a real socket or real pipeline
run. The real pipeline integration (run_text/resume_with_answer actually
working end to end over a real WebSocket) was live-verified manually
against voice_prompter's own repo and a scratch project with two auth
files, covering both the plain-request and clarification-round-trip paths;
these tests cover the protocol/routing logic in isolation.
"""

from __future__ import annotations

import json

from voice_prompter.config import ConfigError
from voice_prompter.runner import PendingClarification, RunResult
from voice_prompter.server import _handle_connection


class _FakeWebSocket:
    def __init__(self, incoming: list[dict]) -> None:
        self._incoming = [json.dumps(m) if not isinstance(m, str) else m for m in incoming]
        self.sent: list[dict] = []

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._incoming:
            raise StopAsyncIteration
        return self._incoming.pop(0)

    async def send(self, raw: str) -> None:
        self.sent.append(json.loads(raw))


async def test_request_message_sends_thinking_then_final_prompt(monkeypatch):
    async def fake_run_text(text, *, session_id):
        assert text == "add a docstring"
        return RunResult(final_text="the final prompt")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    ws = _FakeWebSocket([{"type": "request", "text": "add a docstring", "session_id": "s1"}])
    await _handle_connection(ws)

    assert ws.sent == [
        {"type": "thinking"},
        {"type": "final_prompt", "text": "the final prompt"},
    ]


async def test_request_message_sends_question_when_pending(monkeypatch):
    pending = PendingClarification(
        call_id="c1", call_name="adk_request_input", question="which one?"
    )

    async def fake_run_text(text, *, session_id):
        return RunResult(pending=pending)

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    ws = _FakeWebSocket([{"type": "request", "text": "fix the bug", "session_id": "s1"}])
    await _handle_connection(ws)

    assert ws.sent == [
        {"type": "thinking"},
        {"type": "question", "text": "which one?"},
    ]


async def test_answer_message_resolves_pending_question(monkeypatch):
    pending = PendingClarification(
        call_id="c1", call_name="adk_request_input", question="which one?"
    )

    async def fake_run_text(text, *, session_id):
        return RunResult(pending=pending)

    async def fake_resume_with_answer(answer, pending_arg, *, session_id):
        assert answer == "the first one"
        assert pending_arg is pending
        return RunResult(final_text="resolved prompt")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    monkeypatch.setattr("voice_prompter.server.resume_with_answer", fake_resume_with_answer)

    ws = _FakeWebSocket(
        [
            {"type": "request", "text": "fix the bug", "session_id": "s1"},
            {"type": "answer", "text": "the first one", "session_id": "s1"},
        ]
    )
    await _handle_connection(ws)

    assert ws.sent == [
        {"type": "thinking"},
        {"type": "question", "text": "which one?"},
        {"type": "thinking"},
        {"type": "final_prompt", "text": "resolved prompt"},
    ]


async def test_answer_with_no_pending_question_falls_back_to_request(monkeypatch):
    # An "answer" message with no prior pending question (e.g. the user
    # typed something while the server had nothing pending) should just be
    # treated as a fresh request, not silently dropped or errored.
    calls = []

    async def fake_run_text(text, *, session_id):
        calls.append(text)
        return RunResult(final_text="ok")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    ws = _FakeWebSocket([{"type": "answer", "text": "hello", "session_id": "s1"}])
    await _handle_connection(ws)

    assert calls == ["hello"]
    assert ws.sent[-1] == {"type": "final_prompt", "text": "ok"}


async def test_invalid_json_sends_error_and_continues(monkeypatch):
    async def fake_run_text(text, *, session_id):
        return RunResult(final_text="ok")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    ws = _FakeWebSocket(["not json", {"type": "request", "text": "hi", "session_id": "s1"}])
    await _handle_connection(ws)

    assert ws.sent[0] == {"type": "error", "message": "invalid JSON"}
    assert ws.sent[-1] == {"type": "final_prompt", "text": "ok"}


async def test_unknown_message_type_sends_error():
    ws = _FakeWebSocket([{"type": "bogus", "text": "hi"}])
    await _handle_connection(ws)

    assert ws.sent == [{"type": "error", "message": "unknown message type 'bogus'"}]


async def test_config_error_is_reported_as_error_message(monkeypatch):
    async def fake_run_text(text, *, session_id):
        raise ConfigError("missing GOOGLE_API_KEY")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    ws = _FakeWebSocket([{"type": "request", "text": "hi", "session_id": "s1"}])
    await _handle_connection(ws)

    assert ws.sent == [
        {"type": "thinking"},
        {"type": "error", "message": "missing GOOGLE_API_KEY"},
    ]


async def test_unexpected_exception_is_reported_as_error_message(monkeypatch):
    async def fake_run_text(text, *, session_id):
        raise RuntimeError("boom")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    ws = _FakeWebSocket([{"type": "request", "text": "hi", "session_id": "s1"}])
    await _handle_connection(ws)

    assert ws.sent == [
        {"type": "thinking"},
        {"type": "error", "message": "boom"},
    ]


async def test_missing_session_id_defaults_to_desktop(monkeypatch):
    seen_session_ids = []

    async def fake_run_text(text, *, session_id):
        seen_session_ids.append(session_id)
        return RunResult(final_text="ok")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    ws = _FakeWebSocket([{"type": "request", "text": "hi"}])
    await _handle_connection(ws)

    assert seen_session_ids == ["desktop"]
