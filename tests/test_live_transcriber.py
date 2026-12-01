import time

import pytest
import websockets.exceptions as ws_exceptions
from google.genai import errors as genai_errors

from voice_prompter.speech.live_transcriber import (
    MAX_CUSTOM_VOCABULARY_TERMS,
    MAX_SESSION_SECONDS,
    LiveTranscriber,
    Transcriber,
    TranscriptionError,
    TranscriptionEvent,
    _translate_error,
)


def test_raises_without_api_key():
    with pytest.raises(TranscriptionError, match="GOOGLE_API_KEY"):
        LiveTranscriber()


def test_accepts_explicit_api_key():
    transcriber = LiveTranscriber(api_key="test-key")
    assert transcriber is not None


def test_is_open_false_before_opening():
    transcriber = LiveTranscriber(api_key="test-key")
    assert transcriber.is_open is False


async def test_is_open_false_after_closing_before_ever_opening():
    # close() is safe to call on a never-opened instance (server.py's
    # teardown path can hit this) -- is_open must stay False, not error.
    transcriber = LiveTranscriber(api_key="test-key")
    await transcriber.close()
    assert transcriber.is_open is False


def test_implements_transcriber_protocol(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    transcriber = LiveTranscriber()
    assert isinstance(transcriber, Transcriber)


def test_default_language_is_en_us(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    transcriber = LiveTranscriber()
    assert transcriber._language_codes == ["en-US"]


def test_custom_vocabulary_clamped_to_1000(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    terms = [f"term{i}" for i in range(1500)]
    transcriber = LiveTranscriber(custom_vocabulary=terms)
    assert len(transcriber._custom_vocabulary) == MAX_CUSTOM_VOCABULARY_TERMS


def test_custom_vocabulary_under_limit_unchanged():
    terms = ["pytest", "FastAPI", "reprompter"]
    transcriber = LiveTranscriber(api_key="test-key", custom_vocabulary=terms)
    assert transcriber._custom_vocabulary == terms


def test_config_uses_smart_mode_and_disables_vad():
    transcriber = LiveTranscriber(api_key="test-key", custom_vocabulary=["pytest"])
    config = transcriber._config()
    assert config.response_modalities == ["TEXT"]
    assert config.input_audio_transcription.mode == "SMART"
    assert config.input_audio_transcription.custom_vocabulary == ["pytest"]
    assert config.realtime_input_config.automatic_activity_detection.disabled is True


def test_translate_error_rate_limit():
    exc = genai_errors.ClientError(code=429, response_json={})
    translated = _translate_error(exc)
    assert isinstance(translated, TranscriptionError)
    assert "rate limit" in str(translated).lower()


def test_translate_error_connection_closed():
    exc = ws_exceptions.ConnectionClosedError(None, None)
    translated = _translate_error(exc)
    assert "dropped" in str(translated).lower()


def test_translate_error_generic_api_error():
    exc = genai_errors.ServerError(code=503, response_json={})
    translated = _translate_error(exc)
    assert "503" in str(translated)


def test_translate_error_live_session_dropped_with_ws_close_code():
    # google.genai.live catches the raw websockets ConnectionClosed itself
    # and re-raises it as its own APIError with code set to the WS close
    # code (e.g. 1008) before it ever reaches us -- so the
    # ws_exceptions.ConnectionClosed branch above never actually fires for
    # a dropped Live API session. Before this was handled, it fell through
    # to the generic branch and surfaced an opaque "1008 None. The
    # operation was aborted." straight to the user.
    exc = genai_errors.APIError(code=1008, response_json={})
    translated = _translate_error(exc)
    assert "dropped" in str(translated).lower()
    assert "1008" in str(translated)


def test_translate_error_distinguishes_ws_close_codes_from_http_codes():
    # WS close codes (RFC 6455) start at 1000; no genuine HTTP-derived
    # APIError code reaches that high, so >= 1000 is a safe discriminator
    # -- a real HTTP error code (e.g. 503) must still take the generic
    # branch, not the connection-dropped one.
    exc = genai_errors.APIError(code=503, response_json={})
    translated = _translate_error(exc)
    assert "dropped" not in str(translated).lower()


def test_translate_error_unknown_exception():
    translated = _translate_error(ValueError("boom"))
    assert "boom" in str(translated)


def test_transcription_event_is_frozen():
    event = TranscriptionEvent(text="hello", is_final=True)
    with pytest.raises(AttributeError):
        event.text = "changed"


class _FakeSessionCM:
    def __init__(self):
        self.exited = False

    async def __aexit__(self, *args):
        self.exited = True


async def test_session_limit_closes_and_raises_on_start_turn(monkeypatch):
    transcriber = LiveTranscriber(api_key="test-key")
    fake_cm = _FakeSessionCM()
    transcriber._session_cm = fake_cm
    transcriber._session = object()
    transcriber._session_started_at = time.monotonic() - MAX_SESSION_SECONDS - 1

    with pytest.raises(TranscriptionError, match="10-minute limit"):
        await transcriber.start_turn()

    assert fake_cm.exited is True
    assert transcriber._session is None


async def test_approaching_limit_warns_but_does_not_close(monkeypatch, caplog):
    transcriber = LiveTranscriber(api_key="test-key", warning_seconds=30)
    transcriber._session_started_at = time.monotonic() - (MAX_SESSION_SECONDS - 15)
    assert transcriber._session_limit_reached() is False
    assert transcriber._warned is True
