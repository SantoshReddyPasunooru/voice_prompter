"""Dev tool: stream a WAV file (or synthesize one with macOS `say`) through
the real Gemini Live API and watch interim captions update live, then print
the final transcript. Not part of the installed package.

Usage:
    uv run python scripts/check_transcription.py --text "fix the bug in auth_service.py"
    uv run python scripts/check_transcription.py --wav /path/to/recording.wav
    uv run python scripts/check_transcription.py --text "..." --vocab-root ~/Desktop/mind-map
"""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys
import tempfile
from pathlib import Path

from voice_prompter.speech.live_transcriber import LiveTranscriber
from voice_prompter.speech.vocabulary import extract_vocabulary
from voice_prompter.speech.wav_utils import read_wav_chunks
from voice_prompter.tools.safety import AllowList


def _synthesize_wav(text: str, out_path: Path) -> None:
    aiff_path = out_path.with_suffix(".aiff")
    subprocess.run(["say", "-o", str(aiff_path), text], check=True)
    subprocess.run(
        ["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff_path), str(out_path)],
        check=True,
    )


async def _stream(wav_path: Path, custom_vocabulary: list[str]) -> None:
    transcriber = LiveTranscriber(custom_vocabulary=custom_vocabulary)
    await transcriber.open()

    async def collect_events() -> None:
        async for event in transcriber.events():
            label = "FINAL" if event.is_final else "interim"
            print(f"\r[{label}] {event.text}" + " " * 10)

    collector = asyncio.create_task(collect_events())
    try:
        await transcriber.start_turn()
        for chunk in read_wav_chunks(wav_path):
            await transcriber.send_audio(chunk)
            await asyncio.sleep(0.1)  # roughly real-time pacing for 100ms chunks
        await transcriber.end_turn()
        await asyncio.sleep(2)  # give the server a moment to send the final transcript
    finally:
        collector.cancel()
        await transcriber.close()

    print(f"\nFinal transcript: {transcriber.final_text!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--text", help="Text to synthesize into speech (macOS `say`) and transcribe"
    )
    parser.add_argument("--wav", help="Path to an existing 16kHz mono 16-bit PCM WAV file")
    parser.add_argument(
        "--vocab-root",
        help="Project root to extract custom_vocabulary from (Phase 2's extract_vocabulary)",
    )
    args = parser.parse_args()

    if not args.text and not args.wav:
        parser.error("Provide --text or --wav")

    custom_vocabulary: list[str] = []
    if args.vocab_root:
        root = str(Path(args.vocab_root).expanduser().resolve())
        allow_list = AllowList.from_paths([root])
        custom_vocabulary = extract_vocabulary(root, allow_list)
        print(f"Using {len(custom_vocabulary)} custom vocabulary terms from {root}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        if args.wav:
            wav_path = Path(args.wav).expanduser().resolve()
        else:
            wav_path = Path(tmp_dir) / "sample.wav"
            _synthesize_wav(args.text, wav_path)
            print(f"Synthesized speech to {wav_path}")

        try:
            asyncio.run(_stream(wav_path, custom_vocabulary))
        except KeyboardInterrupt:
            sys.exit(130)


if __name__ == "__main__":
    main()
