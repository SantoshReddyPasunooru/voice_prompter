"""Text-to-speech for the desktop app's voice-only clarifier mode (Phase
14, roadmap_jarvis_ui.md).

Verified live before writing this: Gemini has a dedicated TTS model family
(gemini-*-tts), called through a plain one-shot `generate_content` with
`response_modalities=["AUDIO"]` -- no Live API session needed at all. This
matters architecturally: synthesizing a clarifier's already-generated
question or a finished prompt is a "turn this text into speech" request,
not a live conversational turn, so the simpler, stateless API is the right
fit, not the bidirectional Live API used for transcription (Phase 3).

The response comes back as a complete WAV file (confirmed via its
mime_type and RIFF header, not a bare PCM stream needing a hand-built
header), which is what makes playback on the Electron side trivial --
the browser's own `Audio`/`decodeAudioData` can consume it directly.
"""

from __future__ import annotations

import os

from google import genai
from google.genai import types

TTS_MODEL = "gemini-3.8-flash-lite-tts"  # fast/cheap, matching DEFAULT_MODEL's tier
DEFAULT_VOICE = "Kore"

_client: genai.Client | None = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    return _client


def synthesize_speech(text: str, *, voice: str = DEFAULT_VOICE) -> bytes:
    """Synthesizes `text` to speech, returning a complete WAV file's bytes."""
    response = _get_client().models.generate_content(
        model=TTS_MODEL,
        contents=text,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
                )
            ),
        ),
    )
    part = response.candidates[0].content.parts[0]
    return part.inline_data.data
