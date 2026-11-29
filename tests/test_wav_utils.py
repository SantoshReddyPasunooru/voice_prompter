import wave

import pytest

from voice_prompter.speech.live_transcriber import SAMPLE_RATE_HZ
from voice_prompter.speech.wav_utils import WavFormatError, read_wav_chunks


def _write_wav(path, *, channels=1, sampwidth=2, framerate=SAMPLE_RATE_HZ, seconds=1.0):
    n_frames = int(framerate * seconds)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(sampwidth)
        wav.setframerate(framerate)
        wav.writeframes(b"\x00" * n_frames * sampwidth * channels)


def test_read_wav_chunks_yields_expected_chunk_size(tmp_path):
    path = tmp_path / "sample.wav"
    _write_wav(path, seconds=0.5)
    chunks = list(read_wav_chunks(path, chunk_ms=100))
    # 0.5s at 16kHz / 100ms chunks -> 5 chunks of 100ms each (3200 bytes = 1600 frames * 2 bytes)
    assert len(chunks) == 5
    assert all(len(c) == 3200 for c in chunks)


def test_read_wav_chunks_last_chunk_may_be_shorter(tmp_path):
    path = tmp_path / "sample.wav"
    _write_wav(path, seconds=0.25)
    chunks = list(read_wav_chunks(path, chunk_ms=100))
    assert len(chunks) == 3
    assert len(chunks[0]) == 3200
    assert len(chunks[-1]) < 3200


def test_rejects_wrong_sample_rate(tmp_path):
    path = tmp_path / "bad_rate.wav"
    _write_wav(path, framerate=44100, seconds=0.1)
    with pytest.raises(WavFormatError, match="44100"):
        list(read_wav_chunks(path))


def test_rejects_stereo(tmp_path):
    path = tmp_path / "stereo.wav"
    _write_wav(path, channels=2, seconds=0.1)
    with pytest.raises(WavFormatError, match="channels"):
        list(read_wav_chunks(path))


def test_rejects_wrong_bit_depth(tmp_path):
    path = tmp_path / "8bit.wav"
    _write_wav(path, sampwidth=1, seconds=0.1)
    with pytest.raises(WavFormatError, match="bit"):
        list(read_wav_chunks(path))
