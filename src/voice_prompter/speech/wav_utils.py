"""WAV-file chunking for testing the live transcriber without a microphone.

Phase 3 is built and verified by streaming a recorded WAV file in ~100ms
chunks; Phase 4 replaces this source with real microphone audio using the
exact same chunk format.
"""

from __future__ import annotations

import wave
from collections.abc import Iterator
from pathlib import Path

from voice_prompter.speech.live_transcriber import SAMPLE_RATE_HZ


class WavFormatError(Exception):
    """Raised when a WAV file isn't 16-bit mono PCM at SAMPLE_RATE_HZ."""


def read_wav_chunks(path: str | Path, chunk_ms: int = 100) -> Iterator[bytes]:
    """Yields raw PCM byte chunks of ~`chunk_ms` milliseconds from a WAV file.

    Raises WavFormatError unless the file is mono, 16-bit, and sampled at
    SAMPLE_RATE_HZ (16 kHz) — the exact format LiveTranscriber expects.
    """
    with wave.open(str(path), "rb") as wav:
        if wav.getnchannels() != 1:
            raise WavFormatError(f"{path} is not mono ({wav.getnchannels()} channels).")
        if wav.getsampwidth() != 2:
            raise WavFormatError(f"{path} is not 16-bit PCM ({wav.getsampwidth() * 8}-bit).")
        if wav.getframerate() != SAMPLE_RATE_HZ:
            raise WavFormatError(
                f"{path} is {wav.getframerate()} Hz, expected {SAMPLE_RATE_HZ} Hz."
            )

        frames_per_chunk = max(1, int(SAMPLE_RATE_HZ * chunk_ms / 1000))
        while True:
            chunk = wav.readframes(frames_per_chunk)
            if not chunk:
                return
            yield chunk
