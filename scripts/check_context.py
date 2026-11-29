"""Dev tool: run context_gatherer against a real project and print its
context_bundle, so you can eyeball whether it found the right files. Not
part of the installed package — not wired into the CLI until Phase 5.

Usage:
    uv run python scripts/check_context.py "fix the login bug in my auth service"
    uv run python scripts/check_context.py --root ~/some/other/project "..."
"""

from __future__ import annotations

import argparse
import asyncio
import os

from google.adk.apps import App, ResumabilityConfig
from google.adk.runners import InMemoryRunner
from google.genai import types

from voice_prompter.agents.context_gatherer import build_context_gatherer
from voice_prompter.config import load_settings
from voice_prompter.tools.safety import AllowList


async def _run(root: str, request: str, model: str) -> str:
    allow_list = AllowList.from_paths([root])
    agent = build_context_gatherer(model, allow_list)
    app = App(
        name="check_context",
        root_agent=agent,
        resumability_config=ResumabilityConfig(is_resumable=True),
    )
    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(app_name=app.name, user_id="dev")
    content = types.Content(
        role="user",
        parts=[types.Part.from_text(text=f"My project is at {root}. {request}")],
    )

    final_text = None
    async for event in runner.run_async(user_id="dev", session_id=session.id, new_message=content):
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(p.text or "" for p in event.content.parts)
    return final_text or "(no response)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", help="The request to send, e.g. 'fix the login bug'")
    parser.add_argument(
        "--root", default=".", help="Project root to scope context to (default: cwd)"
    )
    parser.add_argument("--model", default=None, help="Override the model (default: VP_MODEL)")
    args = parser.parse_args()

    root = os.path.abspath(os.path.expanduser(args.root))
    model = args.model or load_settings().model

    print(f"--- root: {root} ---")
    print(f"--- model: {model} ---\n")
    print(asyncio.run(_run(root, args.request, model)))


if __name__ == "__main__":
    main()
