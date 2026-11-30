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

import asyncio
import base64
import json

import pytest

from voice_prompter.config import ConfigError
from voice_prompter.runner import PendingClarification, RunResult
from voice_prompter.server import FINAL_PROMPT_CONFIRMATION, GREETING_TEXT, _handle_connection
from voice_prompter.speech.live_transcriber import TranscriptionError, TranscriptionEvent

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
        # The real yield point a genuine socket recv() provides -- without
        # it, server.py's background transcription-draining task (created
        # via asyncio.create_task on "audio_start") would never actually
        # get a scheduler turn to run, since none of this fake's other
        # methods await anything real either.
        await asyncio.sleep(0)
        if not self._incoming:
            raise StopAsyncIteration
        return self._incoming.pop(0)

    async def send(self, raw: str) -> None:
        self.sent.append(json.loads(raw))


class _FakeTranscriber:
    """Fake LiveTranscriber (speech/live_transcriber.py) for testing the
    audio_* message path without a real Gemini Live session. queue_final
    pre-loads a transcript that events() yields once started; raise_on_open
    simulates the Live API rejecting the connection (e.g. missing
    credentials, rate limit)."""

    def __init__(
        self,
        *,
        raise_on_open: TranscriptionError | None = None,
        final_on_end_turn: str | None = None,
    ) -> None:
        self._raise_on_open = raise_on_open
        # Models the real Live API's own causality: a final transcript only
        # becomes available *because* the turn ended, not independently of
        # it -- queuing it eagerly (before end_turn() is even called) would
        # let a test's drain task see it before a same-turn "cancel" has
        # had a chance to set discard_next_transcript, which doesn't match
        # how the real session behaves.
        self._final_on_end_turn = final_on_end_turn
        self.opened = False
        self.closed = False
        self.start_turn_calls = 0
        self.end_turn_calls = 0
        self.chunks_sent: list[bytes] = []
        self._queue: asyncio.Queue = asyncio.Queue()

    async def open(self) -> None:
        if self._raise_on_open is not None:
            raise self._raise_on_open
        self.opened = True

    async def start_turn(self) -> None:
        self.start_turn_calls += 1

    async def send_audio(self, chunk: bytes) -> None:
        self.chunks_sent.append(chunk)

    async def end_turn(self) -> None:
        self.end_turn_calls += 1
        if self._final_on_end_turn is not None:
            self.queue_final(self._final_on_end_turn)

    async def events(self):
        while True:
            event = await self._queue.get()
            if event is None:
                return
            yield event

    async def close(self) -> None:
        self.closed = True

    def queue_final(self, text: str) -> None:
        self._queue.put_nowait(TranscriptionEvent(text=text, is_final=True))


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


async def test_audio_turn_transcribes_then_runs_the_pipeline(monkeypatch, _fake_tts):
    fake_transcriber = _FakeTranscriber()
    fake_transcriber.queue_final("fix the login bug")

    async def fake_run_text(text, *, session_id):
        assert text == "fix the login bug"
        assert session_id == "voice-session"
        return RunResult(final_text="transcribed prompt")

    monkeypatch.setattr("voice_prompter.server.LiveTranscriber", lambda *a, **k: fake_transcriber)
    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)

    chunk_b64 = base64.b64encode(b"pcm-bytes").decode()
    ws = _FakeWebSocket(
        [
            {"type": "audio_start", "session_id": "voice-session"},
            {"type": "audio_chunk", "audio": chunk_b64, "session_id": "voice-session"},
            {"type": "audio_end", "session_id": "voice-session"},
        ]
    )
    await _handle_connection(ws)

    assert fake_transcriber.opened
    assert fake_transcriber.start_turn_calls == 1
    assert fake_transcriber.chunks_sent == [b"pcm-bytes"]
    assert fake_transcriber.end_turn_calls == 1
    assert fake_transcriber.closed
    assert ws.sent == [
        {"type": "thinking"},
        {"type": "final_prompt", "text": "transcribed prompt", "audio": FAKE_AUDIO_B64},
    ]


async def test_audio_turn_with_pending_question_is_treated_as_an_answer(monkeypatch, _fake_tts):
    # Spoken turns have no explicit "type" the way typed messages do --
    # whether a final transcript answers a pending question or starts a
    # fresh request depends solely on whether one is currently pending.
    pending = PendingClarification(
        call_id="c1", call_name="adk_request_input", question="which one?"
    )
    fake_transcriber = _FakeTranscriber()
    fake_transcriber.queue_final("the first one")

    async def fake_run_text(text, *, session_id):
        return RunResult(pending=pending)

    async def fake_resume_with_answer(answer, pending_arg, *, session_id):
        assert answer == "the first one"
        assert pending_arg is pending
        return RunResult(final_text="resolved prompt")

    monkeypatch.setattr("voice_prompter.server.LiveTranscriber", lambda *a, **k: fake_transcriber)
    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    monkeypatch.setattr("voice_prompter.server.resume_with_answer", fake_resume_with_answer)

    ws = _FakeWebSocket(
        [
            {"type": "request", "text": "fix the bug", "session_id": "s1"},
            {"type": "audio_start", "session_id": "s1"},
            {"type": "audio_end", "session_id": "s1"},
        ]
    )
    await _handle_connection(ws)

    assert ws.sent == [
        {"type": "thinking"},
        {"type": "question", "text": "which one?", "audio": FAKE_AUDIO_B64},
        {"type": "thinking"},
        {"type": "final_prompt", "text": "resolved prompt", "audio": FAKE_AUDIO_B64},
    ]


async def test_audio_start_failure_reports_error_and_ignores_later_chunks(monkeypatch, _fake_tts):
    fake_transcriber = _FakeTranscriber(raise_on_open=TranscriptionError("Live API rate limit"))

    monkeypatch.setattr("voice_prompter.server.LiveTranscriber", lambda *a, **k: fake_transcriber)

    chunk_b64 = base64.b64encode(b"pcm-bytes").decode()
    ws = _FakeWebSocket(
        [
            {"type": "audio_start", "session_id": "s1"},
            # Should be silently ignored -- no turn is open since open() failed.
            {"type": "audio_chunk", "audio": chunk_b64, "session_id": "s1"},
            {"type": "audio_end", "session_id": "s1"},
        ]
    )
    await _handle_connection(ws)

    assert ws.sent == [{"type": "error", "message": "Live API rate limit"}]
    assert fake_transcriber.chunks_sent == []
    assert fake_transcriber.end_turn_calls == 0


async def test_audio_chunk_before_audio_start_is_ignored() -> None:
    ws = _FakeWebSocket([{"type": "audio_chunk", "audio": "", "session_id": "s1"}])
    await _handle_connection(ws)

    assert ws.sent == []


async def test_greet_returns_greeting_with_synthesized_audio(monkeypatch):
    # The cache (_greeting_audio) is module-global and would otherwise leak
    # between tests -- reset it so this test doesn't depend on test order.
    monkeypatch.setattr("voice_prompter.server._greeting_audio", None)
    monkeypatch.setattr("voice_prompter.server.synthesize_speech", lambda text: b"fake-wav-bytes")

    ws = _FakeWebSocket([{"type": "greet", "session_id": "s1"}])
    await _handle_connection(ws)

    assert ws.sent == [{"type": "greeting", "text": GREETING_TEXT, "audio": FAKE_AUDIO_B64}]


async def test_greet_caches_audio_across_multiple_greet_messages(monkeypatch):
    monkeypatch.setattr("voice_prompter.server._greeting_audio", None)
    call_count = 0

    def fake_synthesize_speech(text):
        nonlocal call_count
        call_count += 1
        return b"fake-wav-bytes"

    monkeypatch.setattr("voice_prompter.server.synthesize_speech", fake_synthesize_speech)

    ws = _FakeWebSocket(
        [{"type": "greet", "session_id": "s1"}, {"type": "greet", "session_id": "s1"}]
    )
    await _handle_connection(ws)

    # Synthesized once, even though "greet" was sent twice -- the whole
    # point of the module-level cache.
    assert call_count == 1
    assert ws.sent == [
        {"type": "greeting", "text": GREETING_TEXT, "audio": FAKE_AUDIO_B64},
        {"type": "greeting", "text": GREETING_TEXT, "audio": FAKE_AUDIO_B64},
    ]


async def test_greet_does_not_cache_a_synthesis_failure(monkeypatch):
    monkeypatch.setattr("voice_prompter.server._greeting_audio", None)
    call_count = 0

    def flaky_synthesize_speech(text):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError("api down")
        return b"fake-wav-bytes"

    monkeypatch.setattr("voice_prompter.server.synthesize_speech", flaky_synthesize_speech)

    ws = _FakeWebSocket(
        [{"type": "greet", "session_id": "s1"}, {"type": "greet", "session_id": "s1"}]
    )
    await _handle_connection(ws)

    # A failed synthesis isn't cached as a permanent null -- the second
    # "greet" retries and succeeds.
    assert call_count == 2
    assert ws.sent == [
        {"type": "greeting", "text": GREETING_TEXT, "audio": None},
        {"type": "greeting", "text": GREETING_TEXT, "audio": FAKE_AUDIO_B64},
    ]


async def test_cancel_with_no_open_turn_is_a_safe_noop() -> None:
    # Escape, pressed while idle (or while a text-only conversation is
    # mid-flight) -- nothing to close out, no reply, no crash.
    ws = _FakeWebSocket([{"type": "cancel", "session_id": "s1"}])
    await _handle_connection(ws)

    assert ws.sent == []


async def test_cancel_clears_a_pending_clarifying_question(monkeypatch, _fake_tts):
    # After cancel, the next utterance must be treated as a fresh request,
    # not an answer to the question the user cancelled out of.
    pending = PendingClarification(
        call_id="c1", call_name="adk_request_input", question="which one?"
    )
    seen_is_answer = []

    async def fake_run_text(text, *, session_id):
        seen_is_answer.append(False)
        return RunResult(pending=pending)

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)

    ws = _FakeWebSocket(
        [
            {"type": "request", "text": "fix the bug", "session_id": "s1"},
            {"type": "cancel", "session_id": "s1"},
            {"type": "answer", "text": "never mind, something else", "session_id": "s1"},
        ]
    )
    await _handle_connection(ws)

    # Both "request" and the post-cancel "answer" went through run_text,
    # not resume_with_answer -- state.pending was cleared by "cancel" in
    # between, so the "answer" message's own is_answer=True had nothing to
    # resolve against and fell back to a fresh request (same fallback
    # behavior as test_answer_with_no_pending_question_falls_back_to_request).
    assert ws.sent == [
        {"type": "thinking"},
        {"type": "question", "text": "which one?", "audio": FAKE_AUDIO_B64},
        {"type": "thinking"},
        {"type": "question", "text": "which one?", "audio": FAKE_AUDIO_B64},
    ]


async def test_cancel_during_open_turn_discards_the_transcript(monkeypatch, _fake_tts):
    # Whatever was said before cancelling still surfaces as a final event
    # once end_turn() closes the turn out (the Live API doesn't know it
    # was discarded) -- it must be swallowed, not run through the pipeline.
    fake_transcriber = _FakeTranscriber(final_on_end_turn="fix the login bug")
    pipeline_calls = []

    async def fake_run_text(text, *, session_id):
        pipeline_calls.append(text)
        return RunResult(final_text="should never be reached")

    monkeypatch.setattr("voice_prompter.server.LiveTranscriber", lambda *a, **k: fake_transcriber)
    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)

    ws = _FakeWebSocket(
        [
            {"type": "audio_start", "session_id": "s1"},
            {"type": "cancel", "session_id": "s1"},
        ]
    )
    await _handle_connection(ws)

    assert pipeline_calls == []
    # "cancel" already closed the turn out with the transcriber -- it's
    # not left open waiting for a redundant "audio_end" that never comes.
    assert fake_transcriber.end_turn_calls == 1
    assert ws.sent == []
