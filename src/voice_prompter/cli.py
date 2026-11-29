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


def _message_with_root(text: str, root: str, *, tabs_overview: str = "") -> str:
    """context_gatherer's tools are scoped to an allow-listed root, but the
    model is never otherwise told what that root's path is — without this,
    it has to guess a path when calling get_project_tree_tool/etc., which
    only coincidentally works when the root happens to be the current
    directory. Telling it explicitly avoids that guesswork entirely.

    `tabs_overview` (see _tabs_overview below) is prepended the same way:
    deciding whether list_open_tabs_tool is even worth calling turned out
    to be a judgment call the cheap default model handled unreliably —
    sometimes claiming outright it "can't see your browser tabs" rather
    than checking. Giving it the list up front removes that judgment call
    entirely; it only has to decide whether anything in the list is
    relevant and worth reading further, a much more concrete question.
    """
    prefix = f"My project is at {root}. "
    if tabs_overview:
        prefix += f"{tabs_overview} "
    return f"{prefix}{text}"


def _tabs_overview(deny_list: tuple[str, ...]) -> str:
    """Cheap (titles/URLs only, no page content) up-front listing of open
    browser tabs — see _message_with_root. Never raises: a browser
    automation hiccup here shouldn't block the whole request."""
    try:
        from voice_prompter.tools.browser_tabs import list_open_tabs

        tabs = list_open_tabs(deny_list)
    except Exception:  # noqa: BLE001
        return ""
    if not tabs:
        return ""
    lines = [f"- {t['app']}: {t['title']!r} ({t['url']})" for t in tabs]
    return "Your currently open browser tabs (titles/URLs only):\n" + "\n".join(lines)


MAX_CLARIFICATION_ROUNDS = 3  # safety cap; the clarifier's own instruction caps itself at 2


def _ask_keyboard(question: str) -> str:
    print(f"\n{question}\n")
    try:
        return input("Your answer (Enter to use the defaults): ").strip() or "use the defaults"
    except EOFError:
        # No interactive stdin available (e.g. piped/non-interactive use) --
        # degrade the same way an empty Enter would, rather than crash.
        return "use the defaults"


async def _text_mode(text: str, args: argparse.Namespace) -> None:
    from voice_prompter.config import load_settings
    from voice_prompter.runner import resume_with_answer, run_text

    settings = load_settings()
    root = args.root or settings.context_roots[0]
    session_id = args.session or str(uuid.uuid4())
    tabs_overview = _tabs_overview(settings.browser_deny_list) if settings.browser_enabled else ""
    result = await run_text(
        _message_with_root(text, root, tabs_overview=tabs_overview), session_id=session_id
    )

    rounds = 0
    while result.pending is not None:
        rounds += 1
        if rounds > MAX_CLARIFICATION_ROUNDS:
            print("Error: too many clarification rounds; giving up.", file=sys.stderr)
            sys.exit(1)
        answer = _ask_keyboard(result.pending.question)
        result = await resume_with_answer(answer, result.pending, session_id=session_id)

    _deliver(result.final_text, args)
    print(f"(session: {session_id} — reuse with --session {session_id} for a follow-up)")


async def _voice_mode(args: argparse.Namespace) -> None:
    from voice_prompter.audio.devices import DeviceError, resolve_device, save_last_device
    from voice_prompter.audio.hotkey import PushToTalkListener, parse_hotkey
    from voice_prompter.audio.recorder import AudioRecorder, MicrophoneError
    from voice_prompter.config import load_settings
    from voice_prompter.runner import PendingClarification, resume_with_answer, run_text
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

    context_roots = [args.root] if args.root else list(settings.context_roots)
    allow_list = AllowList.from_paths(context_roots)
    vocab_root = args.vocab_root or context_roots[0]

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

    # When set, the next spoken turn answers this clarifying question
    # (via resume_with_answer) instead of starting a new request (via
    # run_text) — this reuses the exact same hold-hotkey-and-speak
    # mechanism for both, rather than racing a second input source
    # against the hotkey listener's own thread.
    pending: PendingClarification | None = None
    clarification_rounds = 0

    try:
        async for event in transcriber.events():
            if not event.is_final:
                print(f"\r[interim] {event.text}" + " " * 10, end="")
                continue

            print(f"\nTranscript: {event.text}")
            try:
                if pending is not None:
                    result = await resume_with_answer(event.text, pending, session_id=session_id)
                else:
                    tabs_overview = (
                        _tabs_overview(settings.browser_deny_list)
                        if settings.browser_enabled
                        else ""
                    )
                    message = _message_with_root(
                        event.text, context_roots[0], tabs_overview=tabs_overview
                    )
                    result = await run_text(message, session_id=session_id)
            except (ConfigError, MicrophoneError) as exc:
                print(f"Error: {exc}", file=sys.stderr)
                pending = None
                continue
            except Exception as exc:  # noqa: BLE001
                print(f"Error running the pipeline: {exc}", file=sys.stderr)
                pending = None
                continue

            if result.pending is not None:
                clarification_rounds += 1
                if clarification_rounds > MAX_CLARIFICATION_ROUNDS:
                    print("Error: too many clarification rounds; giving up.", file=sys.stderr)
                    pending = None
                    continue
                pending = result.pending
                print(f"\n{pending.question}\n")
                print(f"Hold {args.hotkey_name} to answer by voice, or Ctrl+C to quit.")
                continue

            pending = None
            clarification_rounds = 0
            _deliver(result.final_text, args)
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
        "--root",
        default=None,
        help="Project directory for context_gatherer to read from (default: current directory)",
    )
    parser.add_argument(
        "--vocab-root",
        default=None,
        help="Project root to extract custom_vocabulary from (voice mode; default: --root)",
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

    if args.root:
        # context_gatherer's tools close over the AllowList they were built
        # with (see tools/fs_tools.py) — it can't be changed after the fact
        # by mutating an attribute, only by rebuilding the tool closures.
        from voice_prompter.tools.fs_tools import build_context_tools
        from voice_prompter.tools.safety import AllowList

        agent.context_gatherer.tools = build_context_tools(AllowList.from_paths([args.root]))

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
