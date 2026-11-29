"""Dev tool: manually chains context_gatherer -> reprompter to preview what
Phase 5's SequentialAgent pipeline will do. This is NOT the real pipeline —
that wiring (via {context_bundle} instruction templating, per the roadmap)
is Phase 5's job. This script just runs the two agents back to back so you
can see how gathered context changes the final prompt, ahead of that.

Usage:
    uv run python scripts/check_pipeline.py "fix the login bug in my auth service"
    uv run python scripts/check_pipeline.py --root ~/Desktop/mind-map "..."
"""

from __future__ import annotations

import argparse
import asyncio
import os

from google.adk.agents import LlmAgent
from google.adk.apps import App, ResumabilityConfig
from google.adk.runners import InMemoryRunner
from google.genai import types

from voice_prompter.agents.context_gatherer import build_context_gatherer
from voice_prompter.agents.reprompter import DEFAULT_MODE, build_reprompter
from voice_prompter.config import load_settings
from voice_prompter.tools.safety import AllowList


async def _run_agent(agent: LlmAgent, message: str) -> str:
    app = App(
        name=f"check_{agent.name}",
        root_agent=agent,
        resumability_config=ResumabilityConfig(is_resumable=True),
    )
    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(app_name=app.name, user_id="dev")
    content = types.Content(role="user", parts=[types.Part.from_text(text=message)])

    final_text = None
    async for event in runner.run_async(user_id="dev", session_id=session.id, new_message=content):
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(p.text or "" for p in event.content.parts)
    return final_text or "(no response)"


async def _run_pipeline(root: str, request: str, model: str, mode: str) -> tuple[str, str]:
    allow_list = AllowList.from_paths([root])

    gatherer = build_context_gatherer(model, allow_list)
    bundle = await _run_agent(gatherer, f"My project is at {root}. {request}")

    reprompter = build_reprompter(model, mode=mode)
    combined_message = (
        f"Context gathered from the project:\n{bundle}\n\nOriginal request: {request}"
    )
    final_prompt = await _run_agent(reprompter, combined_message)

    return bundle, final_prompt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", help="The request to send")
    parser.add_argument("--root", default=".", help="Project root (default: cwd)")
    parser.add_argument("--model", default=None, help="Override the model")
    parser.add_argument("--mode", default=DEFAULT_MODE, help="Reprompter output mode")
    args = parser.parse_args()

    root = os.path.abspath(os.path.expanduser(args.root))
    model = args.model or load_settings().model

    bundle, final_prompt = asyncio.run(_run_pipeline(root, args.request, model, args.mode))

    print("=" * 10, "context_bundle (from context_gatherer)", "=" * 10)
    print(bundle)
    print()
    print("=" * 10, "final_prompt (from reprompter, using the bundle above)", "=" * 10)
    print(final_prompt)


if __name__ == "__main__":
    main()
