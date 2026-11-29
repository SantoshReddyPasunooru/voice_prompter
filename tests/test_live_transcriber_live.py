"""Live test: streams a real (TTS-synthesized) WAV file through the actual
Gemini Live API and checks the transcript. Generates its own audio with
macOS `say` + `afconvert`, so it's skipped on non-macOS or if those tools
aren't available, in addition to the usual RUN_LIVE_TESTS=1 gate.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
import wave

import pytest

from voice_prompter.speech.live_transcriber import LiveTranscriber
from voice_prompter.speech.wav_utils import read_wav_chunks

pytestmark = pytest.mark.live

_HAS_TTS_TOOLS = shutil.which("say") is not None and shutil.which("afconvert") is not None


def _synthesize_wav(text: str, out_path) -> None:
    aiff_path = out_path.with_suffix(".aiff")
    subprocess.run(["say", "-o", str(aiff_path), text], check=True)
    subprocess.run(
        ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff_path), str(out_path)],
        check=True,
    )


async def _transcribe_wav(path, custom_vocabulary=None) -> tuple[list[str], str]:
    transcriber = LiveTranscriber(custom_vocabulary=custom_vocabulary)
    await transcriber.open()
    interim_texts: list[str] = []
    try:
        await transcriber.start_turn()
        for chunk in read_wav_chunks(path):
            await transcriber.send_audio(chunk)
            await asyncio.sleep(0.01)
        await transcriber.end_turn()

        async def _collect():
            async for event in transcriber.events():
                if event.is_final:
                    return
                interim_texts.append(event.text)

        try:
            await asyncio.wait_for(_collect(), timeout=15)
        except TimeoutError:
            pass
    finally:
        await transcriber.close()
    return interim_texts, transcriber.final_text


@pytest.mark.skipif(os.environ.get("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to run")
@pytest.mark.skipif(not _HAS_TTS_TOOLS, reason="requires macOS `say` and `afconvert`")
async def test_live_wav_transcription_produces_clean_text(tmp_path):
    wav_path = tmp_path / "sample.wav"
    _synthesize_wav(
        "Please update the pytest configuration in pyproject toml "
        "for the voice prompter project using ruff and fast api.",
        wav_path,
    )
    assert wav_path.is_file()

    interim_texts, final_text = await _transcribe_wav(wav_path)

    assert final_text.strip()
    assert "pytest" in final_text.lower()
    assert "pyproject" in final_text.lower()


@pytest.mark.skipif(os.environ.get("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to run")
@pytest.mark.skipif(not _HAS_TTS_TOOLS, reason="requires macOS `say` and `afconvert`")
async def test_live_smart_mode_cleans_up_disfluencies(tmp_path):
    wav_path = tmp_path / "messy.wav"
    _synthesize_wav(
        "Um, so like, I need, uh, a script that, actually wait, "
        "make it a function, not a script, that adds two numbers.",
        wav_path,
    )

    _, final_text = await _transcribe_wav(wav_path)

    assert final_text.strip()
    lowered = final_text.lower()
    # SMART mode should drop filler words...
    assert " um" not in f" {lowered}"
    assert " uh" not in f" {lowered}"
    # ...and resolve the self-correction toward "function", not "script".
    assert "function" in lowered


def test_wav_format_matches_what_we_generate(tmp_path):
    if not _HAS_TTS_TOOLS:
        pytest.skip("requires macOS `say` and `afconvert`")
    wav_path = tmp_path / "check.wav"
    _synthesize_wav("format check", wav_path)
    with wave.open(str(wav_path), "rb") as wav:
        assert wav.getframerate() == 16000
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
