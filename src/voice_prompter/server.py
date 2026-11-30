"""Local WebSocket service exposing the ADK pipeline to the desktop app
(Phase 13 core, roadmap_jarvis_ui.md). This is deliberately text-only for
now -- audio streaming (mic in, synthesized speech out) is deferred to
Phase 14, which first has to settle how text-to-speech actually works
(Gemini Live's own audio output vs. a dedicated TTS API). This server lets
the Electron frontend (Phase 11) connect and exercise the real pipeline
end to end before that's settled, using typed text as a stand-in for
transcribed speech.

Protocol: one WebSocket connection per client, newline-delimited JSON
messages.

  client -> server:
    {"type": "request", "text": str, "session_id": str}
    {"type": "answer",  "text": str, "session_id": str}

  server -> client:
    {"type": "thinking"}
    {"type": "question", "text": str}
    {"type": "final_prompt", "text": str}
    {"type": "error", "message": str}

Localhost only, not exposed externally -- this is a local companion
process for the desktop app on the same machine, not a multi-tenant API
(see Phase 15/17 in roadmap_jarvis_ui.md for the actual multi-tenant/
accounts story).
"""

from __future__ import annotations

import asyncio
import json
import logging

import websockets

from voice_prompter.config import ConfigError, check_credentials, load_settings
from voice_prompter.runner import PendingClarification, resume_with_answer, run_text

logger = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765


async def _handle_connection(websocket) -> None:
    pending: PendingClarification | None = None
    logger.info("Client connected")

    async for raw_message in websocket:
        try:
            message = json.loads(raw_message)
        except json.JSONDecodeError:
            await websocket.send(json.dumps({"type": "error", "message": "invalid JSON"}))
            continue

        message_type = message.get("type")
        text = message.get("text", "")
        session_id = message.get("session_id") or "desktop"

        if message_type not in ("request", "answer"):
            await websocket.send(
                json.dumps({"type": "error", "message": f"unknown message type {message_type!r}"})
            )
            continue

        await websocket.send(json.dumps({"type": "thinking"}))

        try:
            if message_type == "answer" and pending is not None:
                result = await resume_with_answer(text, pending, session_id=session_id)
            else:
                result = await run_text(text, session_id=session_id)
        except ConfigError as exc:
            await websocket.send(json.dumps({"type": "error", "message": str(exc)}))
            continue
        except Exception as exc:  # noqa: BLE001
            logger.exception("Pipeline run failed")
            await websocket.send(json.dumps({"type": "error", "message": str(exc)}))
            continue

        if result.pending is not None:
            pending = result.pending
            await websocket.send(json.dumps({"type": "question", "text": pending.question}))
        else:
            pending = None
            await websocket.send(json.dumps({"type": "final_prompt", "text": result.final_text}))

    logger.info("Client disconnected")


async def serve(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    check_credentials(load_settings().model)
    async with websockets.serve(_handle_connection, host, port):
        logger.info("voice_prompter local service listening on ws://%s:%s", host, port)
        await asyncio.Future()  # run forever


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        asyncio.run(serve())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
