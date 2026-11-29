import asyncio
import wave

import numpy as np
import sounddevice as sd

from voice_prompter.audio.devices import InputDevice
from voice_prompter.audio.recorder import AudioRecorder, MicrophoneError, translate_microphone_error


def _device(rate: float = 48000.0) -> InputDevice:
    return InputDevice(index=1, name="Fake Mic", default_samplerate=rate, max_input_channels=1)


def test_translate_portaudio_error():
    err = translate_microphone_error(sd.PortAudioError("boom"))
    assert isinstance(err, MicrophoneError)
    assert "System Settings" in str(err)


def test_translate_os_error():
    err = translate_microphone_error(OSError("denied"))
    assert "System Settings" in str(err)


def test_translate_unknown_error_passes_through_message():
    err = translate_microphone_error(ValueError("weird failure"))
    assert "weird failure" in str(err)


async def test_callback_resamples_and_queues_same_rate():
    recorder = AudioRecorder(device=_device(rate=16000.0))
    recorder._loop = asyncio.get_event_loop()

    samples = np.array([0.5, -0.5, 0.25], dtype=np.float32).reshape(-1, 1)
    recorder._callback(samples, 3, None, None)

    chunk = await recorder._queue.get()
    expected = (samples[:, 0] * 32767).astype(np.int16).tobytes()
    assert chunk == expected


async def test_callback_resamples_when_rates_differ():
    recorder = AudioRecorder(device=_device(rate=48000.0))
    recorder._loop = asyncio.get_event_loop()

    samples = np.zeros((4800, 1), dtype=np.float32)  # 100ms at 48kHz
    recorder._callback(samples, 4800, None, None)

    chunk = await recorder._queue.get()
    assert len(chunk) == 3200  # 100ms at 16kHz, 16-bit mono


async def test_callback_writes_to_wav_when_save_path_set(tmp_path):
    save_path = tmp_path / "out.wav"
    recorder = AudioRecorder(device=_device(rate=16000.0), save_path=save_path)
    recorder._loop = asyncio.get_event_loop()
    recorder._wav_writer = wave.open(str(save_path), "wb")
    recorder._wav_writer.setnchannels(1)
    recorder._wav_writer.setsampwidth(2)
    recorder._wav_writer.setframerate(16000)

    samples = np.array([0.1, 0.2], dtype=np.float32).reshape(-1, 1)
    recorder._callback(samples, 2, None, None)
    recorder._wav_writer.close()

    with wave.open(str(save_path), "rb") as wav:
        assert wav.getnframes() == 2


async def test_chunks_stops_on_none_sentinel():
    recorder = AudioRecorder(device=_device())
    recorder._loop = asyncio.get_event_loop()
    await recorder._queue.put(b"abc")
    await recorder._queue.put(None)

    collected = [chunk async for chunk in recorder.chunks()]
    assert collected == [b"abc"]
