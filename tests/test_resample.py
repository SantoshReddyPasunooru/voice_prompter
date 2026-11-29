import numpy as np

from voice_prompter.audio.resample import resample_pcm16


def _sine_wave_pcm16(freq_hz: float, duration_s: float, sample_rate: int) -> bytes:
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)
    wave = (np.sin(2 * np.pi * freq_hz * t) * 10000).astype(np.int16)
    return wave.tobytes()


def test_same_rate_returns_input_unchanged():
    data = _sine_wave_pcm16(440, 0.1, 16000)
    assert resample_pcm16(data, 16000, 16000) == data


def test_empty_input_returns_empty():
    assert resample_pcm16(b"", 48000, 16000) == b""


def test_downsample_48k_to_16k_has_expected_length():
    data = _sine_wave_pcm16(440, 1.0, 48000)
    resampled = resample_pcm16(data, 48000, 16000)
    expected_samples = 16000  # 1 second at 16kHz
    actual_samples = len(resampled) // 2  # 16-bit samples
    assert abs(actual_samples - expected_samples) <= 1


def test_upsample_8k_to_16k_has_expected_length():
    data = _sine_wave_pcm16(440, 1.0, 8000)
    resampled = resample_pcm16(data, 8000, 16000)
    actual_samples = len(resampled) // 2
    assert abs(actual_samples - 16000) <= 1


def test_resample_preserves_amplitude_roughly():
    data = _sine_wave_pcm16(440, 0.5, 48000)
    resampled = resample_pcm16(data, 48000, 16000)
    original = np.frombuffer(data, dtype=np.int16)
    result = np.frombuffer(resampled, dtype=np.int16)
    # Peak amplitude should survive resampling within a small tolerance.
    assert abs(int(np.abs(original).max()) - int(np.abs(result).max())) < 500


def test_tiny_chunk_does_not_crash():
    data = _sine_wave_pcm16(440, 0.001, 48000)  # a handful of samples
    resampled = resample_pcm16(data, 48000, 16000)
    assert isinstance(resampled, bytes)
