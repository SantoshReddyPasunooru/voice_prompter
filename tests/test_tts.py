"""Offline tests for tts.py, mocking the genai client -- the real API call
was live-verified separately (synthesized and played real audio for a
clarifier-style question, confirmed audible)."""

from __future__ import annotations

from types import SimpleNamespace

from voice_prompter import tts


class _FakeModels:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        part = SimpleNamespace(inline_data=SimpleNamespace(data=self.data))
        return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])


class _FakeClient:
    def __init__(self, data: bytes) -> None:
        self.models = _FakeModels(data)


def test_synthesize_speech_returns_the_inline_audio_bytes(monkeypatch):
    fake_client = _FakeClient(b"fake-wav-bytes")
    monkeypatch.setattr(tts, "_get_client", lambda: fake_client)

    result = tts.synthesize_speech("hello")

    assert result == b"fake-wav-bytes"


def test_synthesize_speech_uses_the_tts_model_and_default_voice(monkeypatch):
    fake_client = _FakeClient(b"audio")
    monkeypatch.setattr(tts, "_get_client", lambda: fake_client)

    tts.synthesize_speech("hello")

    call = fake_client.models.calls[0]
    assert call["model"] == tts.TTS_MODEL
    assert call["contents"] == "hello"
    voice_config = call["config"].speech_config.voice_config
    assert voice_config.prebuilt_voice_config.voice_name == tts.DEFAULT_VOICE


def test_synthesize_speech_accepts_a_custom_voice(monkeypatch):
    fake_client = _FakeClient(b"audio")
    monkeypatch.setattr(tts, "_get_client", lambda: fake_client)

    tts.synthesize_speech("hello", voice="Puck")

    call = fake_client.models.calls[0]
    voice_config = call["config"].speech_config.voice_config
    assert voice_config.prebuilt_voice_config.voice_name == "Puck"


def test_get_client_is_memoized(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    tts._client = None
    try:
        first = tts._get_client()
        second = tts._get_client()
        assert first is second
    finally:
        tts._client = None
