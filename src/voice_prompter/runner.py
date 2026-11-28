"""Programmatic entry point: send one message to the app, get the reply text."""

from __future__ import annotations

from google.adk.runners import InMemoryRunner
from google.genai import types

from voice_prompter.agent import app
from voice_prompter.config import check_credentials, load_settings

_runner: InMemoryRunner | None = None
_checked_credentials = False


def _get_runner() -> InMemoryRunner:
    global _runner
    if _runner is None:
        _runner = InMemoryRunner(app=app)
    return _runner


async def _ensure_session(runner: InMemoryRunner, user_id: str, session_id: str | None):
    if session_id is not None:
        existing = await runner.session_service.get_session(
            app_name=app.name, user_id=user_id, session_id=session_id
        )
        if existing is not None:
            return existing
    return await runner.session_service.create_session(
        app_name=app.name, user_id=user_id, session_id=session_id
    )


async def run_text(text: str, *, user_id: str = "local", session_id: str | None = None) -> str:
    """Sends one user message to the app and returns the final reply text."""
    global _checked_credentials
    if not _checked_credentials:
        check_credentials(load_settings().model)
        _checked_credentials = True

    runner = _get_runner()
    session = await _ensure_session(runner, user_id, session_id)

    content = types.Content(role="user", parts=[types.Part.from_text(text=text)])

    final_text: str | None = None
    async for event in runner.run_async(
        user_id=user_id, session_id=session.id, new_message=content
    ):
        if event.is_final_response() and event.content and event.content.parts:
            final_text = "".join(part.text or "" for part in event.content.parts)

    if final_text is None:
        raise RuntimeError("Run ended with no final response text.")
    return final_text
