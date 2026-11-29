"""Linear resampling from a device's native sample rate to the 16kHz
LiveTranscriber expects. Good enough for voice; not studio-quality — if
audio quality ever becomes a problem, swap this for scipy.signal.resample_poly.
"""

from __future__ import annotations

import numpy as np


def resample_pcm16(data: bytes, from_rate: int, to_rate: int) -> bytes:
    """Resamples 16-bit mono PCM `data` from `from_rate` to `to_rate` Hz."""
    if from_rate == to_rate or not data:
        return data

    samples = np.frombuffer(data, dtype=np.int16).astype(np.float64)
    new_length = max(1, round(len(samples) * to_rate / from_rate))
    old_indices = np.arange(len(samples))
    new_indices = np.linspace(0, len(samples) - 1, num=new_length)
    resampled = np.interp(new_indices, old_indices, samples)
    return resampled.astype(np.int16).tobytes()
