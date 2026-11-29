"""voice-prompter CLI: speak or type a request, get a polished prompt.

Voice mode (default, when run interactively with no text argument):
hotkey down -> stream mic audio to the Live API -> hotkey up -> final
transcript -> run the context_gatherer/reprompter pipeline -> show the
transcript next to the final prompt -> deliver it. Hold the hotkey again
for a follow-up in the same session; Ctrl+C to quit.

Text mode (a text argument, or piped/redirected stdin): a single turn,
useful for scripting and for a typed follow-up to a previous voice session
via --session.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import uuid

from voice_prompter.agents.reprompter import DEFAULT_MODE, VALID_MODES
from voice_prompter.config import ConfigError
from voice_prompter.delivery import DeliveryError


def _read_text(arg_text: str | None) -> str | None:
    """Returns the text to send, or None to mean "use voice mode"."""
    if arg_text is not None:
        return arg_text
    if sys.stdin.isatty():
        return None
    text = sys.stdin.read().strip()
    return text or None


def _deliver(final_prompt: str, args: argparse.Namespace) -> None:
    from voice_prompter.delivery import copy_to_clipboard, paste_into_active_app, save_to_file

    print(f"\n{final_prompt}\n")

    try:
        copy_to_clipboard(final_prompt)
        print("(copied to clipboard)")
    except DeliveryError as exc:
        print(f"(could not copy to clipboard: {exc})", file=sys.stderr)

    if args.save:
        path = save_to_file(final_prompt, args.save)
        print(f"(saved to {path})")

    if args.paste:
        try:
            paste_into_active_app()
            print("(pasted into the active app)")
        except DeliveryError as exc:
            print(f"(could not paste: {exc})", file=sys.stderr)


async def _text_mode(text: str, args: argparse.Namespace) -> None:
    from voice_prompter.runner import run_text

    session_id = args.session or str(uuid.uuid4())
    final_prompt = await run_text(text, session_id=session_id)
    _deliver(final_prompt, args)
    print(f"(session: {session_id} — reuse with --session {session_id} for a follow-up)")


async def _voice_mode(args: argparse.Namespace) -> None:
    from voice_prompter.audio.devices import DeviceError, resolve_device, save_last_device
    from voice_prompter.audio.hotkey import PushToTalkListener, parse_hotkey
    from voice_prompter.audio.recorder import AudioRecorder, MicrophoneError
    from voice_prompter.config import load_settings
    from voice_prompter.runner import run_text
    from voice_prompter.speech.live_transcriber import LiveTranscriber, TranscriptionError
    from voice_prompter.speech.vocabulary import extract_vocabulary
    from voice_prompter.tools.safety import AllowList

    settings = load_settings()

    try:
        device = resolve_device(args.device)
    except DeviceError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
    if args.device:
        save_last_device(device.index)

    allow_list = AllowList.from_paths(list(settings.context_roots))
    vocab_root = args.vocab_root or settings.context_roots[0]

    print("Warming up (opening the Live session, scanning project vocabulary)...")
    try:
        vocabulary = await asyncio.to_thread(extract_vocabulary, vocab_root, allow_list)
        transcriber = LiveTranscriber(custom_vocabulary=vocabulary)
        await transcriber.open()
    except TranscriptionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    hotkey = parse_hotkey(args.hotkey_name)
    loop = asyncio.get_event_loop()
    session_id = args.session or str(uuid.uuid4())
    recorder = AudioRecorder(device=device, save_path=args.save_audio)

    print(f"Ready. Hold {args.hotkey_name} to talk, release to finish. Ctrl+C to quit.")
    print(
        f"(session: {session_id} — reuse with --session {session_id} for a typed follow-up later)"
    )

    async def send_chunks() -> None:
        async for chunk in recorder.chunks():
            await transcriber.send_audio(chunk)

    def on_press() -> None:
        print("\n[listening...]")
        recorder.start(loop=loop)
        asyncio.run_coroutine_threadsafe(transcriber.start_turn(), loop)
        asyncio.run_coroutine_threadsafe(send_chunks(), loop)

    def on_release() -> None:
        print("[transcribing...]")
        recorder.stop()
        asyncio.run_coroutine_threadsafe(transcriber.end_turn(), loop)

    listener = PushToTalkListener(hotkey, on_press, on_release)
    listener.start()

    try:
        async for event in transcriber.events():
            if not event.is_final:
                print(f"\r[interim] {event.text}" + " " * 10, end="")
                continue

            print(f"\nTranscript: {event.text}")
            try:
                final_prompt = await run_text(event.text, session_id=session_id)
            except (ConfigError, MicrophoneError) as exc:
                print(f"Error: {exc}", file=sys.stderr)
                continue
            except Exception as exc:  # noqa: BLE001
                print(f"Error running the pipeline: {exc}", file=sys.stderr)
                continue
            _deliver(final_prompt, args)
            print(f"\nHold {args.hotkey_name} again for a follow-up, or Ctrl+C to quit.")
    except KeyboardInterrupt:
        print("\nBye.")
    finally:
        listener.stop()
        await transcriber.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="voice-prompter")
    parser.add_argument("text", nargs="?", default=None, help="Text to send (omit for voice mode)")
    parser.add_argument("--model", default=None, help="Override VP_MODEL for this run")
    parser.add_argument(
        "--mode",
        default=None,
        choices=VALID_MODES,
        help=f"Reprompter output mode (default: {DEFAULT_MODE})",
    )
    parser.add_argument("--save", default=None, help="Also save the final prompt to this file")
    parser.add_argument(
        "--paste",
        action="store_true",
        help="Also paste the final prompt into the active app (needs Accessibility permission)",
    )
    parser.add_argument(
        "--session", default=None, help="Reuse an existing session ID (e.g. for a follow-up edit)"
    )
    parser.add_argument(
        "--device", default=None, help="Input device index or name substring (voice mode)"
    )
    parser.add_argument(
        "--hotkey-name", default="cmd_r", help="Push-to-talk hotkey for voice mode (default: cmd_r)"
    )
    parser.add_argument(
        "--vocab-root",
        default=None,
        help="Project root to extract custom_vocabulary from (voice mode)",
    )
    parser.add_argument(
        "--save-audio", default=None, help="Also save captured audio to this WAV path (voice mode)"
    )
    args = parser.parse_args()

    # voice_prompter/__init__.py imports agent.py (so adk web/run can discover
    # root_agent/app), which builds the pipeline from VP_MODEL at that import
    # time — before this function's argparse ever runs. So --model/--mode
    # can't be applied by setting an env var here; instead, mutate the
    # already-built sub-agents' fields directly.
    from voice_prompter import agent
    from voice_prompter.agents.reprompter import build_instruction
    from voice_prompter.config import resolve_model

    if args.model:
        os.environ["VP_MODEL"] = args.model
        agent.context_gatherer.model = resolve_model(args.model)
        agent.reprompter.model = resolve_model(args.model)

    if args.mode:
        agent.reprompter.instruction = build_instruction(args.mode)

    text = _read_text(args.text)

    try:
        if text is not None:
            asyncio.run(_text_mode(text, args))
        else:
            asyncio.run(_voice_mode(args))
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        sys.exit(130)
    except Exception as exc:  # noqa: BLE001
        if os.environ.get("VP_LOG_LEVEL") == "DEBUG":
            raise
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
