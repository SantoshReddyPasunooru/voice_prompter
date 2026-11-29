"""Dev tool: capture real microphone audio and stream it through the live
transcriber. Not part of the installed package.

Usage:
    uv run python scripts/check_microphone.py --list-devices
    uv run python scripts/check_microphone.py --duration 5
    uv run python scripts/check_microphone.py --duration 5 --save /tmp/out.wav
    uv run python scripts/check_microphone.py --hotkey              # real push-to-talk
    uv run python scripts/check_microphone.py --system-audio        # checks for a loopback device
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from voice_prompter.audio.devices import (
    LOOPBACK_SETUP_MESSAGE,
    DeviceError,
    detect_loopback_device,
    list_input_devices,
    resolve_device,
    save_last_device,
)
from voice_prompter.audio.hotkey import DEFAULT_HOTKEY_NAME, PushToTalkListener, parse_hotkey
from voice_prompter.audio.recorder import AudioRecorder, MicrophoneError
from voice_prompter.speech.live_transcriber import LiveTranscriber, TranscriptionError
from voice_prompter.speech.vocabulary import extract_vocabulary
from voice_prompter.tools.safety import AllowList


def _print_devices() -> None:
    for device in list_input_devices():
        print(f"[{device.index}] {device.name} (default {device.default_samplerate:.0f} Hz)")


async def _print_events(transcriber: LiveTranscriber) -> None:
    async for event in transcriber.events():
        label = "FINAL" if event.is_final else "interim"
        print(f"\r[{label}] {event.text}" + " " * 10)


async def run_duration(
    device, duration: float, save_path: str | None, custom_vocabulary: list[str]
) -> None:
    recorder = AudioRecorder(device=device, save_path=save_path)
    transcriber = LiveTranscriber(custom_vocabulary=custom_vocabulary)
    await transcriber.open()

    printer = asyncio.create_task(_print_events(transcriber))
    recorder.start()
    await transcriber.start_turn()

    async def send_chunks() -> None:
        async for chunk in recorder.chunks():
            await transcriber.send_audio(chunk)

    sender = asyncio.create_task(send_chunks())
    print(f"Recording for {duration}s — speak now...")
    await asyncio.sleep(duration)
    recorder.stop()
    await sender
    await transcriber.end_turn()
    await asyncio.sleep(2)  # give the server a moment to send the final transcript
    printer.cancel()
    await transcriber.close()

    print(f"\nFinal transcript: {transcriber.final_text!r}")


async def run_hotkey(
    device, hotkey_name: str, save_path: str | None, custom_vocabulary: list[str]
) -> None:
    transcriber = LiveTranscriber(custom_vocabulary=custom_vocabulary)
    await transcriber.open()
    recorder = AudioRecorder(device=device, save_path=save_path)
    loop = asyncio.get_event_loop()

    sender_task: asyncio.Task | None = None

    async def send_chunks() -> None:
        async for chunk in recorder.chunks():
            await transcriber.send_audio(chunk)

    def on_press() -> None:
        print("\n[listening... speak now]")
        recorder.start(loop=loop)  # called from pynput's listener thread, not the asyncio thread
        asyncio.run_coroutine_threadsafe(transcriber.start_turn(), loop)
        nonlocal sender_task
        sender_task = asyncio.run_coroutine_threadsafe(send_chunks(), loop)

    def on_release() -> None:
        print("[processing...]")
        recorder.stop()
        asyncio.run_coroutine_threadsafe(transcriber.end_turn(), loop)

    hotkey = parse_hotkey(hotkey_name)
    listener = PushToTalkListener(hotkey, on_press, on_release)
    print(f"Hold {hotkey_name} to talk, release to finish. Ctrl+C to quit.")
    listener.start()

    try:
        await _print_events(transcriber)
    except KeyboardInterrupt:
        pass
    finally:
        listener.stop()
        await transcriber.close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--list-devices", action="store_true", help="List input devices and exit")
    parser.add_argument(
        "--system-audio", action="store_true", help="Check for a loopback (system audio) device"
    )
    parser.add_argument(
        "--duration", type=float, help="Record for this many seconds (no hotkey needed)"
    )
    parser.add_argument(
        "--hotkey", action="store_true", help="Real push-to-talk mode (hold hotkey, speak, release)"
    )
    parser.add_argument(
        "--hotkey-name",
        default=DEFAULT_HOTKEY_NAME,
        help=f"Hotkey name (default: {DEFAULT_HOTKEY_NAME})",
    )
    parser.add_argument(
        "--device", help="Device index or name substring (default: last used / system default)"
    )
    parser.add_argument("--save", help="Also save the captured (resampled) audio to this WAV path")
    parser.add_argument("--vocab-root", help="Project root to extract custom_vocabulary from")
    args = parser.parse_args()

    if args.list_devices:
        _print_devices()
        return

    if args.system_audio:
        loopback = detect_loopback_device()
        if loopback is None:
            print(LOOPBACK_SETUP_MESSAGE)
            sys.exit(1)
        print(f"Found loopback device: [{loopback.index}] {loopback.name}")
        return

    try:
        device = resolve_device(args.device)
    except DeviceError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.device:
        save_last_device(device.index)
    print(f"Using device [{device.index}] {device.name}")

    custom_vocabulary: list[str] = []
    if args.vocab_root:
        allow_list = AllowList.from_paths([args.vocab_root])
        custom_vocabulary = extract_vocabulary(args.vocab_root, allow_list)
        print(f"Using {len(custom_vocabulary)} custom vocabulary terms from {args.vocab_root}")

    try:
        if args.hotkey:
            asyncio.run(run_hotkey(device, args.hotkey_name, args.save, custom_vocabulary))
        elif args.duration:
            asyncio.run(run_duration(device, args.duration, args.save, custom_vocabulary))
        else:
            parser.error("Provide --duration, --hotkey, --list-devices, or --system-audio")
    except (MicrophoneError, TranscriptionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
