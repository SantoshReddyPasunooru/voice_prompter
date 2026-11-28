"""voice-prompter CLI: send text, print the reply."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

from voice_prompter.agents.reprompter import VALID_MODES
from voice_prompter.config import ConfigError


def _read_text(arg_text: str | None) -> str:
    if arg_text is not None:
        return arg_text
    return sys.stdin.read().strip()


def main() -> None:
    parser = argparse.ArgumentParser(prog="voice-prompter")
    parser.add_argument("text", nargs="?", default=None, help="Text to send (or read from stdin)")
    parser.add_argument("--model", default=None, help="Override VP_MODEL for this run")
    parser.add_argument(
        "--mode",
        default=None,
        choices=VALID_MODES,
        help="Reprompter output mode (default: detailed)",
    )
    args = parser.parse_args()

    # voice_prompter/__init__.py imports agent.py (so adk web/run can discover
    # root_agent/app), which builds the reprompter from VP_MODEL at that import
    # time — before this function's argparse ever runs. So --model/--mode can't
    # be applied by setting an env var here; instead, mutate the already-built
    # root_agent's fields directly.
    from voice_prompter import agent
    from voice_prompter.agents.reprompter import build_instruction
    from voice_prompter.config import resolve_model
    from voice_prompter.runner import run_text

    if args.model:
        os.environ["VP_MODEL"] = args.model
        agent.root_agent.model = resolve_model(args.model)

    if args.mode:
        agent.root_agent.instruction = build_instruction(args.mode)

    text = _read_text(args.text)

    try:
        reply = asyncio.run(run_text(text))
    except ConfigError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
    except Exception as exc:  # noqa: BLE001
        if os.environ.get("VP_LOG_LEVEL") == "DEBUG":
            raise
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    print(reply)


if __name__ == "__main__":
    main()
