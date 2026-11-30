"""Offline tests for server.py's message-routing logic (_handle_connection),
using a fake WebSocket connection -- not a real socket, real pipeline run,
or real speech synthesis (synthesize_speech is live-verified separately in
test_tts.py and by actually playing generated audio). The real pipeline
integration (run_text/resume_with_answer actually working end to end over
a real WebSocket) was live-verified manually against voice_prompter's own
repo and a scratch project with two auth files, covering both the
plain-request and clarification-round-trip paths; these tests cover the
protocol/routing logic in isolation.
"""

from __future__ import annotations

import json

import pytest

from voice_prompter.config import ConfigError
from voice_prompter.runner import PendingClarification, RunResult
from voice_prompter.server import FINAL_PROMPT_CONFIRMATION, _handle_connection

FAKE_AUDIO_B64 = "ZmFrZS13YXYtYnl0ZXM="  # base64 of "fake-wav-bytes"


@pytest.fixture
def _fake_tts(monkeypatch):
    """Stubs the whole speech-synthesis step for tests that don't care
    about it -- not autouse, since the three _synthesize_base64 tests near
    the bottom need the real function with only its inner synthesize_speech
    call mocked, not this wrapper replaced outright."""

    async def fake_synthesize_base64(text):
        return FAKE_AUDIO_B64

    monkeypatch.setattr("voice_prompter.server._synthesize_base64", fake_synthesize_base64)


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


async def test_request_message_sends_thinking_then_final_prompt(monkeypatch, _fake_tts):
    async def fake_run_text(text, *, session_id):
        assert text == "add a docstring"
        return RunResult(final_text="the final prompt")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    ws = _FakeWebSocket([{"type": "request", "text": "add a docstring", "session_id": "s1"}])
    await _handle_connection(ws)

    assert ws.sent == [
        {"type": "thinking"},
        {"type": "final_prompt", "text": "the final prompt", "audio": FAKE_AUDIO_B64},
    ]


async def test_request_message_sends_question_when_pending(monkeypatch, _fake_tts):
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
        {"type": "question", "text": "which one?", "audio": FAKE_AUDIO_B64},
    ]


async def test_answer_message_resolves_pending_question(monkeypatch, _fake_tts):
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
        {"type": "question", "text": "which one?", "audio": FAKE_AUDIO_B64},
        {"type": "thinking"},
        {"type": "final_prompt", "text": "resolved prompt", "audio": FAKE_AUDIO_B64},
    ]


async def test_answer_with_no_pending_question_falls_back_to_request(monkeypatch, _fake_tts):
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
    assert ws.sent[-1] == {"type": "final_prompt", "text": "ok", "audio": FAKE_AUDIO_B64}


async def test_invalid_json_sends_error_and_continues(monkeypatch, _fake_tts):
    async def fake_run_text(text, *, session_id):
        return RunResult(final_text="ok")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    ws = _FakeWebSocket(["not json", {"type": "request", "text": "hi", "session_id": "s1"}])
    await _handle_connection(ws)

    assert ws.sent[0] == {"type": "error", "message": "invalid JSON"}
    assert ws.sent[-1] == {"type": "final_prompt", "text": "ok", "audio": FAKE_AUDIO_B64}


async def test_unknown_message_type_sends_error():
    ws = _FakeWebSocket([{"type": "bogus", "text": "hi"}])
    await _handle_connection(ws)

    assert ws.sent == [{"type": "error", "message": "unknown message type 'bogus'"}]


async def test_config_error_is_reported_as_error_message(monkeypatch, _fake_tts):
    async def fake_run_text(text, *, session_id):
        raise ConfigError("missing GOOGLE_API_KEY")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    ws = _FakeWebSocket([{"type": "request", "text": "hi", "session_id": "s1"}])
    await _handle_connection(ws)

    assert ws.sent == [
        {"type": "thinking"},
        {"type": "error", "message": "missing GOOGLE_API_KEY"},
    ]


async def test_unexpected_exception_is_reported_as_error_message(monkeypatch, _fake_tts):
    async def fake_run_text(text, *, session_id):
        raise RuntimeError("boom")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    ws = _FakeWebSocket([{"type": "request", "text": "hi", "session_id": "s1"}])
    await _handle_connection(ws)

    assert ws.sent == [
        {"type": "thinking"},
        {"type": "error", "message": "boom"},
    ]


async def test_missing_session_id_defaults_to_desktop(monkeypatch, _fake_tts):
    seen_session_ids = []

    async def fake_run_text(text, *, session_id):
        seen_session_ids.append(session_id)
        return RunResult(final_text="ok")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    ws = _FakeWebSocket([{"type": "request", "text": "hi"}])
    await _handle_connection(ws)

    assert seen_session_ids == ["desktop"]


async def test_tts_failure_degrades_to_text_only_audio_null(monkeypatch):
    # _synthesize_base64 itself already swallows exceptions and returns
    # None (see its own docstring/implementation) -- this confirms that
    # None flows through to the client as a null "audio" field rather than
    # the whole response being lost.
    async def fake_run_text(text, *, session_id):
        return RunResult(final_text="ok despite tts failure")

    async def failing_synthesize_base64(text):
        return None

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    monkeypatch.setattr("voice_prompter.server._synthesize_base64", failing_synthesize_base64)

    ws = _FakeWebSocket([{"type": "request", "text": "hi", "session_id": "s1"}])
    await _handle_connection(ws)

    assert ws.sent == [
        {"type": "thinking"},
        {"type": "final_prompt", "text": "ok despite tts failure", "audio": None},
    ]


async def test_synthesize_base64_returns_none_when_tts_raises(monkeypatch):
    from voice_prompter.server import _synthesize_base64

    def raising_synthesize_speech(text):
        raise RuntimeError("api down")

    monkeypatch.setattr("voice_prompter.server.synthesize_speech", raising_synthesize_speech)

    result = await _synthesize_base64("hello")

    assert result is None


async def test_synthesize_base64_returns_base64_encoded_audio(monkeypatch):
    from voice_prompter.server import _synthesize_base64

    monkeypatch.setattr("voice_prompter.server.synthesize_speech", lambda text: b"fake-wav-bytes")

    result = await _synthesize_base64("hello")

    assert result == FAKE_AUDIO_B64


async def test_final_prompt_synthesizes_a_short_confirmation_not_the_full_text(monkeypatch):
    # A long structured prompt read aloud in full is both a bad listening
    # experience and, confirmed live, large enough to blow past the
    # WebSocket message size limit -- only this fixed short phrase should
    # ever reach synthesize_speech for a final_prompt.
    seen_texts = []

    async def fake_run_text(text, *, session_id):
        return RunResult(final_text="a" * 5000)

    async def recording_synthesize_base64(text):
        seen_texts.append(text)
        return FAKE_AUDIO_B64

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    monkeypatch.setattr("voice_prompter.server._synthesize_base64", recording_synthesize_base64)

    ws = _FakeWebSocket([{"type": "request", "text": "hi", "session_id": "s1"}])
    await _handle_connection(ws)

    assert seen_texts == [FINAL_PROMPT_CONFIRMATION]
    assert ws.sent[-1]["text"] == "a" * 5000
