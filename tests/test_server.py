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
import dataclasses
import json

import pytest

from voice_prompter.config import ConfigError
from voice_prompter.runner import PendingClarification, RunResult
from voice_prompter.server import (
    EXECUTOR_AGENT_NAME,
    FINAL_PROMPT_CONFIRMATION,
    GREETING_TEXT,
    _context_roots_overview,
    _handle_connection,
    _message_with_context,
)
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


@pytest.fixture(autouse=True)
def _no_context_overview(monkeypatch):
    """Neutralizes the context-roots overview _run_pipeline_turn prepends
    to every fresh request (see test_context_overview.py-style tests
    below for that behavior in isolation) -- otherwise nearly every
    routing test in this file would need updating to account for a prefix
    unrelated to what it's actually testing. Real content (the module's
    own _settings.context_roots, read from this machine's actual
    voice_prompter.toml) would also make those tests environment-
    dependent, which this avoids entirely."""
    monkeypatch.setattr("voice_prompter.server._message_with_context", lambda text, roots: text)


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
        raise_on_start_turn: TranscriptionError | None = None,
        final_on_end_turn: str | None = None,
    ) -> None:
        self._raise_on_open = raise_on_open
        self._raise_on_start_turn = raise_on_start_turn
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
        if self._raise_on_start_turn is not None:
            raise self._raise_on_start_turn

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

    @property
    def is_open(self) -> bool:
        return self.opened and not self.closed

    def queue_final(self, text: str) -> None:
        self._queue.put_nowait(TranscriptionEvent(text=text, is_final=True))


async def test_request_message_sends_thinking_then_final_prompt(monkeypatch, _fake_tts):
    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
        assert text == "add a docstring"
        return RunResult(final_text="the final prompt")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    ws = _FakeWebSocket([{"type": "request", "text": "add a docstring", "session_id": "s1"}])
    await _handle_connection(ws)

    assert ws.sent == [
        {"type": "thinking"},
        {"type": "final_prompt", "text": "the final prompt", "audio": FAKE_AUDIO_B64},
    ]


async def test_pipeline_run_sends_a_stage_message_per_on_stage_call(monkeypatch, _fake_tts):
    # Phase 20 item A: run_text's on_stage callback becomes a "stage"
    # message sent between "thinking" and the turn's outcome -- a cheap
    # progress signal, not token-level streaming.
    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
        await on_stage("context_gatherer")
        await on_stage("reprompter")
        return RunResult(final_text="the final prompt")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    ws = _FakeWebSocket([{"type": "request", "text": "add a docstring", "session_id": "s1"}])
    await _handle_connection(ws)

    assert ws.sent == [
        {"type": "thinking"},
        {"type": "stage", "stage": "context_gatherer"},
        {"type": "stage", "stage": "reprompter"},
        {"type": "final_prompt", "text": "the final prompt", "audio": FAKE_AUDIO_B64},
    ]


async def test_final_text_from_the_executor_sends_action_complete_not_final_prompt(
    monkeypatch, _fake_tts
):
    # Phase 20 item B: the executor's own plain-English report of a real
    # action ("I've opened TextEdit for you") is not a crafted prompt --
    # it must not get the generic "copied to clipboard" confirmation or
    # the final_prompt message type a client would clipboard-copy.
    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
        return RunResult(final_text="I've opened TextEdit for you", final_text_source="executor")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    ws = _FakeWebSocket([{"type": "request", "text": "open TextEdit", "session_id": "s1"}])
    await _handle_connection(ws)

    assert ws.sent == [
        {"type": "thinking"},
        {
            "type": "action_complete",
            "text": "I've opened TextEdit for you",
            "audio": FAKE_AUDIO_B64,
        },
    ]


async def test_small_talk_reply_also_sends_action_complete(monkeypatch, _fake_tts):
    # Phase 22: a small-talk reply ("Yes, I can hear you!") shares the
    # exact same handling as a real action's report -- not a crafted
    # prompt, nothing to clipboard-copy -- so it reuses this same wire
    # message type rather than a new one the client would treat
    # identically anyway.
    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
        return RunResult(final_text="Yes, I can hear you!", final_text_source="small_talk")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    ws = _FakeWebSocket([{"type": "request", "text": "can you hear me?", "session_id": "s1"}])
    await _handle_connection(ws)

    assert ws.sent == [
        {"type": "thinking"},
        {"type": "action_complete", "text": "Yes, I can hear you!", "audio": FAKE_AUDIO_B64},
    ]


async def test_action_complete_synthesizes_the_actual_text_not_the_generic_confirmation(
    monkeypatch,
):
    seen_texts = []

    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
        return RunResult(final_text="I've opened TextEdit for you", final_text_source="executor")

    async def recording_synthesize_base64(text):
        seen_texts.append(text)
        return FAKE_AUDIO_B64

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    monkeypatch.setattr("voice_prompter.server._synthesize_base64", recording_synthesize_base64)

    ws = _FakeWebSocket([{"type": "request", "text": "open TextEdit", "session_id": "s1"}])
    await _handle_connection(ws)

    assert seen_texts == ["I've opened TextEdit for you"]
    assert FINAL_PROMPT_CONFIRMATION not in seen_texts


async def test_final_text_from_the_reprompter_still_sends_final_prompt(monkeypatch, _fake_tts):
    # Regression guard: an explicit non-executor source must take the
    # existing final_prompt path unchanged.
    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
        assert EXECUTOR_AGENT_NAME == "executor"
        return RunResult(final_text="the crafted prompt", final_text_source="reprompter")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    ws = _FakeWebSocket([{"type": "request", "text": "write a haiku", "session_id": "s1"}])
    await _handle_connection(ws)

    assert ws.sent == [
        {"type": "thinking"},
        {"type": "final_prompt", "text": "the crafted prompt", "audio": FAKE_AUDIO_B64},
    ]


async def test_request_message_sends_question_when_pending(monkeypatch, _fake_tts):
    pending = PendingClarification(
        call_id="c1", call_name="adk_request_input", question="which one?"
    )

    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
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

    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
        return RunResult(pending=pending)

    async def fake_resume_with_answer(answer, pending_arg, *, session_id, on_stage=None):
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

    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
        calls.append(text)
        return RunResult(final_text="ok")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    ws = _FakeWebSocket([{"type": "answer", "text": "hello", "session_id": "s1"}])
    await _handle_connection(ws)

    assert calls == ["hello"]
    assert ws.sent[-1] == {"type": "final_prompt", "text": "ok", "audio": FAKE_AUDIO_B64}


async def test_invalid_json_sends_error_and_continues(monkeypatch, _fake_tts):
    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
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
    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
        raise ConfigError("missing GOOGLE_API_KEY")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    ws = _FakeWebSocket([{"type": "request", "text": "hi", "session_id": "s1"}])
    await _handle_connection(ws)

    assert ws.sent == [
        {"type": "thinking"},
        {"type": "error", "message": "missing GOOGLE_API_KEY"},
    ]


async def test_unexpected_exception_is_reported_as_error_message(monkeypatch, _fake_tts):
    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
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

    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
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
    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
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

    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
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

    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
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

    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
        return RunResult(pending=pending)

    async def fake_resume_with_answer(answer, pending_arg, *, session_id, on_stage=None):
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


async def test_dead_transcriber_is_replaced_not_reused_on_the_next_audio_start(
    monkeypatch, _fake_tts
):
    # Regression test: a TranscriptionError mid-connection (e.g. the Live
    # session closing with a policy/idle-timeout WS code) used to leave
    # `transcriber` pointing at the same dead object -- every later
    # audio_start skipped creating a fresh one (it only does that when
    # transcriber is None), so one blip silently broke voice input for the
    # rest of the connection until the whole app was restarted.
    dead_transcriber = _FakeTranscriber(
        raise_on_start_turn=TranscriptionError("connection dropped unexpectedly (code 1008)")
    )
    fresh_transcriber = _FakeTranscriber()
    fresh_transcriber.queue_final("fix the login bug")
    made = [dead_transcriber, fresh_transcriber]

    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
        assert text == "fix the login bug"
        return RunResult(final_text="transcribed prompt")

    monkeypatch.setattr("voice_prompter.server.LiveTranscriber", lambda *a, **k: made.pop(0))
    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)

    chunk_b64 = base64.b64encode(b"pcm-bytes").decode()
    ws = _FakeWebSocket(
        [
            {"type": "audio_start", "session_id": "s1"},  # dies on start_turn
            {"type": "audio_start", "session_id": "s1"},  # must open a fresh transcriber
            {"type": "audio_chunk", "audio": chunk_b64, "session_id": "s1"},
            {"type": "audio_end", "session_id": "s1"},
        ]
    )
    await _handle_connection(ws)

    assert dead_transcriber.closed
    assert fresh_transcriber.opened
    assert fresh_transcriber.chunks_sent == [b"pcm-bytes"]
    assert fresh_transcriber.end_turn_calls == 1
    assert ws.sent[0] == {
        "type": "error",
        "message": "connection dropped unexpectedly (code 1008)",
    }
    assert ws.sent[-1] == {
        "type": "final_prompt",
        "text": "transcribed prompt",
        "audio": FAKE_AUDIO_B64,
    }


async def test_successful_turn_proactively_closes_the_session_for_the_next_turn(
    monkeypatch, _fake_tts
):
    # Regression test: the Live session used to stay open for the whole
    # connection, sitting idle for however long the pipeline took to
    # answer -- long enough, with the executor stage's extra model/
    # browser-action calls, to reliably outlast Gemini's own idle-
    # connection timeout and get closed server-side right as the user
    # tried to speak again (surfacing as an opaque 1008 error). Closing
    # proactively right after the final transcript, and opening fresh on
    # the next audio_start, means there's no idle window left to time out
    # in -- and unlike the dead-transcriber case above, no error should
    # ever surface here; this is a clean, expected close, not a drop.
    first_transcriber = _FakeTranscriber()
    first_transcriber.queue_final("fix the login bug")
    second_transcriber = _FakeTranscriber()
    second_transcriber.queue_final("add a docstring")
    made = [first_transcriber, second_transcriber]

    responses = iter(["first prompt", "second prompt"])

    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
        return RunResult(final_text=next(responses))

    monkeypatch.setattr("voice_prompter.server.LiveTranscriber", lambda *a, **k: made.pop(0))
    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)

    chunk_b64 = base64.b64encode(b"pcm-bytes").decode()
    ws = _FakeWebSocket(
        [
            {"type": "audio_start", "session_id": "s1"},
            {"type": "audio_chunk", "audio": chunk_b64, "session_id": "s1"},
            {"type": "audio_end", "session_id": "s1"},
            {"type": "audio_start", "session_id": "s1"},
            {"type": "audio_chunk", "audio": chunk_b64, "session_id": "s1"},
            {"type": "audio_end", "session_id": "s1"},
        ]
    )
    await _handle_connection(ws)

    assert first_transcriber.opened
    assert first_transcriber.closed  # closed right after its final transcript, not at teardown
    assert second_transcriber.opened  # a genuinely new session, not the first one reused
    assert second_transcriber.end_turn_calls == 1
    assert not any(event.get("type") == "error" for event in ws.sent)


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

    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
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

    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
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


def test_context_roots_overview_lists_each_roots_top_level_contents(tmp_path):
    root_a = tmp_path / "desktop"
    root_a.mkdir()
    (root_a / "mind-map").mkdir()
    (root_a / "notes.txt").touch()
    (root_a / ".hidden").mkdir()  # dotfiles excluded

    root_b = tmp_path / "developer"
    root_b.mkdir()
    (root_b / "voice_prompter").mkdir()

    overview = _context_roots_overview((str(root_a), str(root_b)))

    assert str(root_a) in overview
    assert "mind-map" in overview
    assert "notes.txt" in overview
    assert ".hidden" not in overview
    assert str(root_b) in overview
    assert "voice_prompter" in overview


def test_context_roots_overview_skips_empty_or_missing_roots(tmp_path):
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    missing_root = tmp_path / "does-not-exist"

    overview = _context_roots_overview((str(empty_root), str(missing_root)))

    assert overview == ""


def test_context_roots_overview_caps_entries_per_root(tmp_path):
    root = tmp_path / "cluttered"
    root.mkdir()
    for i in range(50):
        (root / f"file{i:02d}.txt").touch()

    overview = _context_roots_overview((str(root),))

    assert "+10 more" in overview


def test_message_with_context_prepends_overview_when_roots_given(tmp_path):
    root = tmp_path / "desktop"
    root.mkdir()
    (root / "mind-map").mkdir()

    result = _message_with_context("explain the project", (str(root),))

    assert result.endswith("explain the project")
    assert "mind-map" in result


def test_message_with_context_passes_text_through_when_no_overview(tmp_path):
    missing_root = tmp_path / "does-not-exist"

    result = _message_with_context("explain the project", (str(missing_root),))

    assert result == "explain the project"


async def test_fresh_request_is_prefixed_with_context_overview(monkeypatch, _fake_tts, tmp_path):
    # The one test that deliberately re-enables the real _message_with_context
    # (overriding the autouse _no_context_overview fixture, which replaced
    # it with a passthrough) to confirm _run_pipeline_turn actually calls
    # it for a fresh request. Re-assigns the module attribute back to the
    # real function this test file imported at module load time, before
    # any patching happened -- not monkeypatch.undo(), which would also
    # revert _fake_tts's unrelated patch since both share one monkeypatch
    # instance for the whole test.
    root = tmp_path / "desktop"
    root.mkdir()
    (root / "mind-map").mkdir()
    monkeypatch.setattr("voice_prompter.server._message_with_context", _message_with_context)
    # _settings is a frozen Settings dataclass -- can't mutate context_roots
    # in place, so swap in a replacement with just that field changed.
    from voice_prompter import server as server_module

    monkeypatch.setattr(
        "voice_prompter.server._settings",
        dataclasses.replace(server_module._settings, context_roots=(str(root),)),
    )

    seen_texts = []

    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
        seen_texts.append(text)
        return RunResult(final_text="ok")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)

    ws = _FakeWebSocket([{"type": "request", "text": "explain the project", "session_id": "s1"}])
    await _handle_connection(ws)

    assert len(seen_texts) == 1
    assert "mind-map" in seen_texts[0]
    assert seen_texts[0].endswith("explain the project")


async def test_fast_path_request_skips_the_context_overview(monkeypatch, _fake_tts, tmp_path):
    # Live-verified bug: prepending the context overview unconditionally
    # made is_fast_path_request(text) always fail (the text no longer
    # starts with "open "/"launch "/"start ") -- so Phase 19's fast path
    # never actually engaged through this real entry point, only when
    # called directly. A fast-path-matching request must reach run_text
    # with its raw text, unprefixed.
    root = tmp_path / "desktop"
    root.mkdir()
    (root / "mind-map").mkdir()
    monkeypatch.setattr("voice_prompter.server._message_with_context", _message_with_context)
    from voice_prompter import server as server_module

    monkeypatch.setattr(
        "voice_prompter.server._settings",
        dataclasses.replace(server_module._settings, context_roots=(str(root),)),
    )

    seen_texts = []

    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
        seen_texts.append(text)
        return RunResult(final_text="ok")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)

    ws = _FakeWebSocket([{"type": "request", "text": "open TextEdit for me", "session_id": "s1"}])
    await _handle_connection(ws)

    assert seen_texts == ["open TextEdit for me"]


async def test_mode_action_skips_the_context_overview_for_any_phrasing(
    monkeypatch, _fake_tts, tmp_path
):
    # Phase 21: an explicit mode="action" must skip the overview the same
    # way the fast-path heuristic match does, even for text the heuristic
    # itself would never match -- the whole point of an explicit override.
    root = tmp_path / "desktop"
    root.mkdir()
    (root / "mind-map").mkdir()
    monkeypatch.setattr("voice_prompter.server._message_with_context", _message_with_context)
    from voice_prompter import server as server_module

    monkeypatch.setattr(
        "voice_prompter.server._settings",
        dataclasses.replace(server_module._settings, context_roots=(str(root),)),
    )

    seen = []

    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
        seen.append((text, mode))
        return RunResult(final_text="ok")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)

    ws = _FakeWebSocket(
        [
            {
                "type": "request",
                "text": "please fix the login bug for me",
                "session_id": "s1",
                "mode": "action",
            }
        ]
    )
    await _handle_connection(ws)

    assert seen == [("please fix the login bug for me", "action")]


async def test_mode_prompt_still_applies_the_context_overview(monkeypatch, _fake_tts, tmp_path):
    # Phase 21: an explicit mode="prompt" must NOT skip the overview even
    # for an obvious action request -- full context gathering is the
    # entire point of Prompt mode.
    root = tmp_path / "desktop"
    root.mkdir()
    (root / "mind-map").mkdir()
    monkeypatch.setattr("voice_prompter.server._message_with_context", _message_with_context)
    from voice_prompter import server as server_module

    monkeypatch.setattr(
        "voice_prompter.server._settings",
        dataclasses.replace(server_module._settings, context_roots=(str(root),)),
    )

    seen = []

    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
        seen.append((text, mode))
        return RunResult(final_text="ok")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)

    ws = _FakeWebSocket(
        [{"type": "request", "text": "open Chrome", "session_id": "s1", "mode": "prompt"}]
    )
    await _handle_connection(ws)

    assert len(seen) == 1
    text, mode = seen[0]
    assert mode == "prompt"
    assert "mind-map" in text
    assert text.endswith("open Chrome")


async def test_unrecognized_mode_value_falls_back_to_auto(monkeypatch, _fake_tts):
    seen_modes = []

    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
        seen_modes.append(mode)
        return RunResult(final_text="ok")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)

    ws = _FakeWebSocket(
        [{"type": "request", "text": "hello", "session_id": "s1", "mode": "banana"}]
    )
    await _handle_connection(ws)

    assert seen_modes == [None]


async def test_audio_turn_uses_the_mode_sent_with_audio_start(monkeypatch, _fake_tts):
    # Phase 21: a spoken turn's mode isn't known until audio_start --
    # there's no later message to carry it with, so it must be
    # remembered (_ConnectionState.mode) until the eventual transcript
    # triggers the actual pipeline run.
    fake_transcriber = _FakeTranscriber()
    fake_transcriber.queue_final("open Chrome")

    seen = []

    async def fake_run_text(text, *, session_id, on_stage=None, mode=None):
        seen.append((text, mode))
        return RunResult(final_text="ok")

    monkeypatch.setattr("voice_prompter.server.run_text", fake_run_text)
    monkeypatch.setattr("voice_prompter.server.LiveTranscriber", lambda *a, **k: fake_transcriber)

    ws = _FakeWebSocket(
        [
            {"type": "audio_start", "session_id": "voice-session", "mode": "prompt"},
            {"type": "audio_end", "session_id": "voice-session"},
        ]
    )
    await _handle_connection(ws)

    assert seen == [("open Chrome", "prompt")]
