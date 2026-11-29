"""Streams microphone audio into an asyncio queue of 16kHz mono 16-bit PCM
chunks, resampling from the device's native rate if needed. Produces the
exact same chunk format Phase 3's WAV-file testing established, so it
plugs directly into LiveTranscriber.send_audio().
"""

from __future__ import annotations

import asyncio
import logging
import wave
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import sounddevice as sd

from voice_prompter.audio.devices import InputDevice, resolve_device
from voice_prompter.audio.resample import resample_pcm16
from voice_prompter.speech.live_transcriber import SAMPLE_RATE_HZ

logger = logging.getLogger(__name__)

CHUNK_MS = 100


class MicrophoneError(Exception):
    """Raised when the microphone can't be opened (missing permission, no device, etc.)."""


def translate_microphone_error(exc: Exception) -> MicrophoneError:
    if isinstance(exc, sd.PortAudioError | OSError):
        return MicrophoneError(
            "Could not access the microphone. On macOS, grant microphone access in "
            "System Settings → Privacy & Security → Microphone for your terminal "
            f"app, then try again. ({exc})"
        )
    return MicrophoneError(f"Could not start audio capture: {exc}")


class AudioRecorder:
    """Captures audio from an input device into an async stream of
    SAMPLE_RATE_HZ mono 16-bit PCM chunks."""

    def __init__(
        self,
        device: InputDevice | None = None,
        *,
        save_path: str | Path | None = None,
    ) -> None:
        self.device = device or resolve_device()
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue()
        self._stream: sd.InputStream | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._save_path = Path(save_path) if save_path else None
        self._wav_writer: wave.Wave_write | None = None

    def _callback(self, indata, _frames, _time_info, status) -> None:
        if status:
            logger.warning("Audio input status: %s", status)
        pcm16 = (indata[:, 0] * 32767).astype(np.int16).tobytes()
        resampled = resample_pcm16(pcm16, int(self.device.default_samplerate), SAMPLE_RATE_HZ)
        if self._wav_writer is not None:
            self._wav_writer.writeframes(resampled)
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, resampled)

    def start(self, loop: asyncio.AbstractEventLoop | None = None) -> None:
        """Starts capture. Pass `loop` explicitly when calling from a
        non-asyncio thread (e.g. a pynput hotkey callback) — without it,
        this assumes it's being called from the running event loop's own
        thread."""
        self._loop = loop or asyncio.get_event_loop()
        if self._save_path is not None:
            self._wav_writer = wave.open(str(self._save_path), "wb")
            self._wav_writer.setnchannels(1)
            self._wav_writer.setsampwidth(2)
            self._wav_writer.setframerate(SAMPLE_RATE_HZ)

        blocksize = max(1, int(self.device.default_samplerate * CHUNK_MS / 1000))
        try:
            self._stream = sd.InputStream(
                device=self.device.index,
                channels=1,
                samplerate=self.device.default_samplerate,
                blocksize=blocksize,
                dtype="float32",
                callback=self._callback,
            )
            self._stream.start()
        except Exception as exc:  # noqa: BLE001
            raise translate_microphone_error(exc) from exc

    async def chunks(self) -> AsyncIterator[bytes]:
        while True:
            chunk = await self._queue.get()
            if chunk is None:
                return
            yield chunk

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if self._wav_writer is not None:
            self._wav_writer.close()
            self._wav_writer = None
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._queue.put_nowait, None)
