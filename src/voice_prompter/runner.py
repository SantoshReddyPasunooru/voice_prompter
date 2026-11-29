"""Programmatic entry point: send one message to the app, get the reply text.

Uses a SQLite-backed session service (not InMemoryRunner) so prompt
history survives between CLI invocations, matching what `adk web`/`adk
run` already do with their own .adk/session.db.
"""

from __future__ import annotations

from pathlib import Path

from google.adk.runners import Runner
from google.adk.sessions.sqlite_session_service import SqliteSessionService
from google.genai import types

from voice_prompter.agent import app
from voice_prompter.config import check_credentials, load_settings

DEFAULT_SESSION_DB_PATH = load_settings().project_root / ".adk" / "session.db"

_runner: Runner | None = None
_checked_credentials = False


def _get_runner() -> Runner:
    global _runner
    if _runner is None:
        db_path = Path(DEFAULT_SESSION_DB_PATH)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        _runner = Runner(app=app, session_service=SqliteSessionService(db_path=str(db_path)))
    return _runner


async def _ensure_session(runner: Runner, user_id: str, session_id: str | None):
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
