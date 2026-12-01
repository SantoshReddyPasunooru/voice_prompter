"""Live transcription via the Gemini Live API (gemini-3.5-transcribe-live).

Automatic activity detection is disabled — push-to-talk (Phase 4's hotkey)
controls turn boundaries explicitly via start_turn()/end_turn(), not voice
activity detection. Built and verified by streaming a recorded WAV file in
~100ms chunks (speech/wav_utils.py, scripts/check_transcription.py), so it
doesn't depend on Phase 4's microphone capture.

is_open exists for server.py's reuse-across-turns pattern: a dropped
Live session was traced to Gemini's own idle-connection timeout --
server.py used to keep one session open for an entire WebSocket
connection, sitting idle for however long the pipeline took to answer
(now longer, with the executor stage's extra model/browser-action
calls), which reliably outlasted whatever idle window Google allows and
closed the session server-side (WS code 1008) right as the user tried
to speak again. The real fix lives in server.py (close proactively once
a turn's final transcript is captured, open fresh on the next
audio_start) -- is_open is just the public way for it to tell a stale
instance apart from a reusable one.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import websockets.exceptions as ws_exceptions
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

logger = logging.getLogger(__name__)

MODEL_NAME = "gemini-3.5-transcribe-live"
SAMPLE_RATE_HZ = 16000
AUDIO_MIME_TYPE = f"audio/pcm;rate={SAMPLE_RATE_HZ}"

MAX_SESSION_SECONDS = 10 * 60  # Live API's per-session limit
DEFAULT_WARNING_SECONDS = 30  # warn this long before the hard limit
MAX_CUSTOM_VOCABULARY_TERMS = 1000


class TranscriptionError(Exception):
    """Raised for missing credentials, rate limits, or dropped connections."""


@dataclass(frozen=True)
class TranscriptionEvent:
    """One update from the transcription engine.

    In SMART mode, a final event's `text` is the whole transcript so far,
    not a delta — callers should replace their buffer, not append.
    """

    text: str
    is_final: bool


@runtime_checkable
class Transcriber(Protocol):
    """Minimal interface so other engines (non-streaming Gemini, Cloud
    Speech-to-Text V2, local faster-whisper) can be swapped in later
    without touching the rest of the pipeline."""

    async def open(self) -> None: ...
    async def start_turn(self) -> None: ...
    async def send_audio(self, chunk: bytes) -> None: ...
    async def end_turn(self) -> None: ...
    def events(self) -> AsyncIterator[TranscriptionEvent]: ...
    async def close(self) -> None: ...


def _translate_error(exc: Exception) -> TranscriptionError:
    if isinstance(exc, genai_errors.ClientError) and exc.code == 429:
        return TranscriptionError(
            "Gemini Live API rate limit reached. Wait a moment and try again."
        )
    if isinstance(exc, ws_exceptions.ConnectionClosed | ConnectionError):
        return TranscriptionError(
            "The live transcription connection dropped unexpectedly. Try again."
        )
    # google-genai's live.py already catches the raw websockets ConnectionClosed
    # itself and re-raises it as its own APIError (code set to the WS close
    # code, e.g. 1008) before it ever reaches us — so the branch above never
    # actually fires for a dropped Live API session, and this fell through to
    # the generic branch below, surfacing an opaque "1008 None. The operation
    # was aborted." to the user. WS close codes (RFC 6455) start at 1000; a
    # genuine HTTP-derived APIError code never reaches that high, so this is a
    # safe, non-overlapping discriminator between the two causes.
    if isinstance(exc, genai_errors.APIError) and exc.code is not None and exc.code >= 1000:
        return TranscriptionError(
            f"The live transcription connection dropped unexpectedly (code {exc.code}). Try again."
        )
    if isinstance(exc, genai_errors.APIError):
        return TranscriptionError(f"Gemini Live API error ({exc.code}): {exc}")
    return TranscriptionError(f"Live transcription failed: {exc}")


class LiveTranscriber:
    """Streams audio to the Gemini Live API and yields interim/final
    transcription events."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        language_codes: list[str] | None = None,
        custom_vocabulary: list[str] | None = None,
        model: str = MODEL_NAME,
        warning_seconds: float = DEFAULT_WARNING_SECONDS,
    ) -> None:
        self._api_key = api_key or os.environ.get("GOOGLE_API_KEY")
        if not self._api_key:
            raise TranscriptionError(
                "Set GOOGLE_API_KEY in .env (get one at https://aistudio.google.com/apikey)."
            )

        self._language_codes = language_codes if language_codes is not None else ["en-US"]
        self._custom_vocabulary = self._clamp_vocabulary(custom_vocabulary or [])
        self._model = model
        self._warning_seconds = warning_seconds

        self._client = genai.Client(api_key=self._api_key)
        self._session_cm = None
        self._session = None
        self._session_started_at: float | None = None
        self._warned = False
        self.final_text = ""

    @property
    def is_open(self) -> bool:
        """Whether this instance still has a live session -- False once
        close() has run (deliberately, or after a dropped-session error).
        Callers reusing one LiveTranscriber across multiple turns (see
        server.py) check this before reusing it, rather than reaching
        into a private attribute themselves."""
        return self._session is not None

    @staticmethod
    def _clamp_vocabulary(terms: list[str]) -> list[str]:
        if len(terms) > MAX_CUSTOM_VOCABULARY_TERMS:
            logger.warning(
                "custom_vocabulary has %d terms; the Live API allows at most %d — truncating.",
                len(terms),
                MAX_CUSTOM_VOCABULARY_TERMS,
            )
            return terms[:MAX_CUSTOM_VOCABULARY_TERMS]
        return terms

    def _config(self) -> types.LiveConnectConfig:
        return types.LiveConnectConfig(
            response_modalities=["TEXT"],
            input_audio_transcription=types.AudioTranscriptionConfig(
                mode="SMART",
                language_codes=self._language_codes,
                custom_vocabulary=self._custom_vocabulary,
            ),
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(disabled=True),
            ),
        )

    async def open(self) -> None:
        """Opens the underlying Live API session. Call once before any turn."""
        try:
            self._session_cm = self._client.aio.live.connect(
                model=self._model, config=self._config()
            )
            self._session = await self._session_cm.__aenter__()
        except Exception as exc:  # noqa: BLE001
            raise _translate_error(exc) from exc
        self._session_started_at = time.monotonic()

    def _elapsed(self) -> float:
        if self._session_started_at is None:
            return 0.0
        return time.monotonic() - self._session_started_at

    def _session_limit_reached(self) -> bool:
        elapsed = self._elapsed()
        if not self._warned and elapsed >= MAX_SESSION_SECONDS - self._warning_seconds:
            logger.warning(
                "Live transcription session approaching the 10-minute limit (%.0fs elapsed).",
                elapsed,
            )
            self._warned = True
        return elapsed >= MAX_SESSION_SECONDS

    async def start_turn(self) -> None:
        if self._session_limit_reached():
            await self.close()
            raise TranscriptionError(
                "Live transcription session hit the 10-minute limit and was closed."
            )
        try:
            await self._session.send_realtime_input(activity_start=types.ActivityStart())
        except Exception as exc:  # noqa: BLE001
            raise _translate_error(exc) from exc

    async def send_audio(self, chunk: bytes) -> None:
        if self._session_limit_reached():
            await self.close()
            raise TranscriptionError(
                "Live transcription session hit the 10-minute limit and was closed."
            )
        try:
            await self._session.send_realtime_input(
                media=types.Blob(data=chunk, mime_type=AUDIO_MIME_TYPE)
            )
        except Exception as exc:  # noqa: BLE001
            raise _translate_error(exc) from exc

    async def end_turn(self) -> None:
        try:
            await self._session.send_realtime_input(activity_end=types.ActivityEnd())
        except Exception as exc:  # noqa: BLE001
            raise _translate_error(exc) from exc

    async def events(self) -> AsyncIterator[TranscriptionEvent]:
        """Yields interim and final transcription events until the server
        ends the turn/session. Closes and returns early if the session hits
        its 10-minute limit mid-stream, so the caller still gets whatever
        final_text was captured before then."""
        try:
            async for message in self._session.receive():
                if self._session_limit_reached():
                    await self.close()
                    return
                content = message.server_content
                if content is None:
                    continue
                interim = content.interim_input_transcription
                if interim and interim.text:
                    yield TranscriptionEvent(text=interim.text, is_final=False)
                final = content.input_transcription
                if final and final.text:
                    self.final_text = final.text
                    yield TranscriptionEvent(text=self.final_text, is_final=True)
        except Exception as exc:  # noqa: BLE001
            raise _translate_error(exc) from exc

    async def close(self) -> None:
        if self._session_cm is not None:
            try:
                await self._session_cm.__aexit__(None, None, None)
            except Exception:  # noqa: BLE001
                pass
            self._session_cm = None
            self._session = None
