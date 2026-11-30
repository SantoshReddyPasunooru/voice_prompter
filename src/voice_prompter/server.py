"""Local WebSocket service exposing the ADK pipeline to the desktop app
(Phase 13 core, roadmap_jarvis_ui.md), now with synthesized speech for
clarifying questions and the final prompt (Phase 14). Audio *input* (mic
streaming/transcription) is still deferred -- this only covers audio out;
requests are still typed text until that lands.

Protocol: one WebSocket connection per client, newline-delimited JSON
messages.

  client -> server:
    {"type": "request", "text": str, "session_id": str}
    {"type": "answer",  "text": str, "session_id": str}

  server -> client:
    {"type": "thinking"}
    {"type": "question", "text": str, "audio": str | null}
    {"type": "final_prompt", "text": str, "audio": str | null}
    {"type": "error", "message": str}

"audio", when present, is base64-encoded WAV bytes (see tts.py) -- null if
speech synthesis failed, so a TTS hiccup degrades to text-only instead of
losing the response entirely. For "final_prompt", "audio" narrates a short
fixed confirmation phrase, NOT the full prompt text -- reading a whole
multi-section structured prompt aloud is a bad listening experience, and
the roadmap's own Phase 11 "done when" criterion calls for exactly "a
short spoken confirmation" here, not a full readout. The full prompt text
still goes out in "text" for clipboard/caption display, just not spoken.

Localhost only, not exposed externally -- this is a local companion
process for the desktop app on the same machine, not a multi-tenant API
(see Phase 15/17 in roadmap_jarvis_ui.md for the actual multi-tenant/
accounts story).
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging

import websockets

from voice_prompter.config import ConfigError, check_credentials, load_settings
from voice_prompter.runner import PendingClarification, resume_with_answer, run_text
from voice_prompter.tts import synthesize_speech

logger = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765

# Spoken in place of the full final_prompt text -- see the module docstring
# for why. Kept short and fixed rather than templated, since there's
# nothing request-specific worth saying here: the clipboard copy is the
# actual deliverable.
FINAL_PROMPT_CONFIRMATION = "Done. I've put your prompt together and copied it to the clipboard."

# websockets.serve()'s own default (1 MiB) is comfortably exceeded by a
# base64-encoded WAV for anything more than a few seconds of speech --
# confirmed live when a final_prompt message hit ~6 MB. This is a
# localhost-only companion process (see module docstring), so a generous
# ceiling is low-risk; 20 MiB comfortably covers several minutes of audio.
MAX_MESSAGE_SIZE = 20 * 1024 * 1024


async def _synthesize_base64(text: str) -> str | None:
    """Speech synthesis is a blocking network call -- run it off the event
    loop so one client's TTS request can't stall every other connection.
    Returns None (not a raised exception) on failure, so a TTS hiccup
    degrades to text-only rather than losing the response."""
    try:
        audio_bytes = await asyncio.to_thread(synthesize_speech, text)
    except Exception:  # noqa: BLE001
        logger.exception("Speech synthesis failed")
        return None
    return base64.b64encode(audio_bytes).decode("ascii")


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
            audio = await _synthesize_base64(pending.question)
            await websocket.send(
                json.dumps({"type": "question", "text": pending.question, "audio": audio})
            )
        else:
            pending = None
            audio = await _synthesize_base64(FINAL_PROMPT_CONFIRMATION)
            await websocket.send(
                json.dumps({"type": "final_prompt", "text": result.final_text, "audio": audio})
            )

    logger.info("Client disconnected")


async def serve(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    check_credentials(load_settings().model)
    async with websockets.serve(_handle_connection, host, port, max_size=MAX_MESSAGE_SIZE):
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
