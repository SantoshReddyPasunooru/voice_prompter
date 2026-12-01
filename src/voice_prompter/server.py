"""Local WebSocket service exposing the ADK pipeline to the desktop app
(Phase 13 core, roadmap_jarvis_ui.md), with synthesized speech for
clarifying questions and the final prompt (Phase 14), and streamed mic
audio in (this phase, the audio bridge) -- transcribed via the exact same
LiveTranscriber the CLI's voice mode already uses (speech/live_transcriber.py),
not a new engine. Text requests/answers remain supported too, for the test
scripts and anything else that wants to talk to this service directly.

Protocol: one WebSocket connection per client, newline-delimited JSON
messages.

  client -> server:
    {"type": "request",    "text": str, "session_id": str, "mode": str | null}
    {"type": "answer",     "text": str, "session_id": str, "mode": str | null}
    {"type": "greet",      "session_id": str}
    {"type": "cancel",     "session_id": str}
    {"type": "audio_start", "session_id": str, "mode": str | null}
    {"type": "audio_chunk", "audio": str, "session_id": str}
    {"type": "audio_end",   "session_id": str}
    (audio_* messages carry a push-to-talk turn's mic audio: base64-encoded
    16kHz mono 16-bit PCM chunks, matching speech/live_transcriber.py's
    AUDIO_MIME_TYPE exactly -- the client is expected to resample/encode to
    that format itself, same as the CLI's own AudioRecorder does.)

"mode" (Phase 21, "UI modes") is the desktop panel's explicit Action/
Auto/Prompt slider position -- "action", "prompt", or omitted/null/
anything else (the slider's neutral "Auto" position) for today's
existing auto-detect behavior, unchanged. For a spoken turn, the mode
sent with "audio_start" is what applies once the eventual transcript
triggers a pipeline run -- there's no later message to carry it with,
since the turn's text isn't known until the transcript arrives.
"answer"'s own "mode" is accepted for protocol symmetry but has no
effect: resuming a paused run always continues on whichever runner
originally paused (see runner.py's PendingClarification.runner_kind),
regardless of the slider's current position.

  server -> client:
    {"type": "thinking"}
    {"type": "stage", "stage": str}
    {"type": "greeting", "text": str, "audio": str | null}
    {"type": "question", "text": str, "audio": str | null}
    {"type": "final_prompt", "text": str, "audio": str | null}
    {"type": "action_complete", "text": str, "audio": str | null}
    {"type": "error", "message": str}

"stage" (Phase 20 item A) fires once per pipeline stage, the instant its
first event of this turn arrives -- "context_gatherer", "clarifier",
"reprompter", or "executor" (the raw agent name; the client owns mapping
that to display copy, not this protocol). Purely a progress signal
between "thinking" and the turn's actual outcome message below -- no
text content of its own, and no token-level streaming involved.

"action_complete" (Phase 20 item B) is "final_prompt"'s sibling for when
the finished turn's text came from the executor (a real action just
taken, e.g. "I've opened TextEdit for you") rather than the reprompter
(a crafted prompt meant for clipboard handoff). Speaking
FINAL_PROMPT_CONFIRMATION and clipboard-copying the executor's own
report used to happen for this case too -- wrong on both counts, since
there's no prompt here to paste anywhere. "text" is the actual thing
that happened; the client should NOT clipboard-copy it the way it does
for "final_prompt".

"greet" is the double-tap-to-open flow's opener (main.js): the client
sends it right after showing the window, the server replies with a fixed
greeting ("Hey, what's up?") synthesized once and cached module-wide --
it never changes, so there's no reason to pay for a fresh TTS call every
time someone opens the app.

"cancel" is the Escape-to-quit flow (main.js): clears any pending
clarifying question, and if a spoken turn is currently open, closes it
out with the transcriber (so the Live API turn doesn't stay open
indefinitely) but discards whatever it transcribed instead of running the
pipeline on it -- the user asked to cancel, not to submit whatever they'd
said so far. Produces no reply; the client already resets its own UI the
moment it sends this.

"audio", when present, is base64-encoded WAV bytes (see tts.py) -- null if
speech synthesis failed, so a TTS hiccup degrades to text-only instead of
losing the response entirely. For "final_prompt", "audio" narrates a short
fixed confirmation phrase, NOT the full prompt text -- reading a whole
multi-section structured prompt aloud is a bad listening experience, and
the roadmap's own Phase 11 "done when" criterion calls for exactly "a
short spoken confirmation" here, not a full readout. The full prompt text
still goes out in "text" for clipboard/caption display, just not spoken.

A spoken turn (audio_start...audio_chunk*...audio_end) produces exactly
the same "thinking"/"question"/"final_prompt"/"error" events as a typed
"request"/"answer" -- transcription just supplies the text. Whether a
final transcript is treated as an answer to a pending clarifying question
or a fresh request depends only on whether one is currently pending, the
same rule the CLI's own voice mode uses, since a spoken turn has no
explicit "type" the way a typed message does.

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
from pathlib import Path

import websockets

from voice_prompter.config import ConfigError, check_credentials, load_settings
from voice_prompter.fast_path import is_fast_path_request
from voice_prompter.runner import PendingClarification, RunResult, resume_with_answer, run_text
from voice_prompter.speech.live_transcriber import LiveTranscriber, TranscriptionError
from voice_prompter.tts import synthesize_speech

logger = logging.getLogger(__name__)

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765

# Unlike the CLI (one --root per invocation), the desktop app has no
# single "current project" -- it's one long-running process meant to
# answer about whatever the user happens to be asking about. Loaded once
# at import time (same pattern as agent.py's own _settings), not re-read
# per request: these folders don't change while the backend is running.
_settings = load_settings()

# Only the top level of each allowed root, not a recursive walk -- enough
# for the model to recognize "the mind-map project" or "my desktop" by
# name and navigate there itself with its own tools, without the prompt
# turning into a full directory dump. Capped per-root so a huge folder
# (a cluttered ~/Desktop) can't blow up the prompt.
MAX_ENTRIES_PER_ROOT = 40

# Spoken in place of the full final_prompt text -- see the module docstring
# for why. Kept short and fixed rather than templated, since there's
# nothing request-specific worth saying here: the clipboard copy is the
# actual deliverable.
FINAL_PROMPT_CONFIRMATION = "Done. I've put your prompt together and copied it to the clipboard."

# Matches the literal agent name agents/executor.py's build_executor()
# assigns (name="executor") -- same string pipeline.py's own
# get_sub_agent(pipeline, "executor") already relies on; no shared
# constant exists for it elsewhere in this codebase to import instead.
EXECUTOR_AGENT_NAME = "executor"

# Matches runner.py's RunResult.final_text_source for a Phase 22 small-
# talk reply (no agent/runner involved at all for these, so there's no
# real "agent name" to match -- just a fixed string both modules agree
# on).
SMALL_TALK_SOURCE = "small_talk"

# The double-tap-to-open flow's opener -- fixed and short, same reasoning
# as FINAL_PROMPT_CONFIRMATION above.
GREETING_TEXT = "Hey, what's up?"

# Synthesized once, lazily, and reused for every "greet" message on every
# connection -- the phrase never changes, so repeating the TTS call would
# just be wasted latency and API cost. Left as None (not cached) on a
# synthesis failure so the next "greet" retries rather than caching a
# permanent null.
_greeting_audio: str | None = None

# websockets.serve()'s own default (1 MiB) is comfortably exceeded by a
# base64-encoded WAV for anything more than a few seconds of speech --
# confirmed live when a final_prompt message hit ~6 MB. This is a
# localhost-only companion process (see module docstring), so a generous
# ceiling is low-risk; 20 MiB comfortably covers several minutes of audio.
MAX_MESSAGE_SIZE = 20 * 1024 * 1024


class _ConnectionState:
    """State shared between the message loop (text requests/answers) and
    the background transcription-draining task (spoken turns) for one
    connection -- a plain mutable holder since both sides need to read and
    write the same fields, not a copy each. `voice_session_id` is read by
    the draining task on every final transcript, so it always reflects the
    most recent "audio_start" rather than whatever was current when the
    task was created."""

    def __init__(self) -> None:
        self.pending: PendingClarification | None = None
        self.voice_session_id: str = "desktop"
        # Whether a spoken turn is currently open on the transcriber (between
        # "audio_start" and "audio_end") -- "cancel" only needs to close one
        # out if one is actually open.
        self.turn_open: bool = False
        # Set by "cancel" while a turn is open: the *next* final transcript
        # the draining task sees is the leftover from that cancelled turn,
        # not a new request -- swallow it once instead of running the
        # pipeline on whatever was said before the user cancelled.
        self.discard_next_transcript: bool = False
        # Phase 21: the mode slider's position as of the most recent
        # "audio_start" -- read by the draining task once the eventual
        # transcript arrives, since a spoken turn's text isn't known yet
        # at audio_start time, so there's nowhere else to carry it.
        self.mode: str | None = None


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


async def _get_greeting_audio() -> str | None:
    global _greeting_audio
    if _greeting_audio is None:
        _greeting_audio = await _synthesize_base64(GREETING_TEXT)
    return _greeting_audio


async def _send_json(websocket, send_lock: asyncio.Lock, payload: dict) -> None:
    # The message loop and the transcription-draining task can both want to
    # send on the same connection at once (e.g. an error from one overlapping
    # a question from the other) -- serialize so two concurrent sends can
    # never interleave into a corrupted frame.
    async with send_lock:
        await websocket.send(json.dumps(payload))


def _context_roots_overview(context_roots: tuple[str, ...]) -> str:
    """Shallow (one level deep) listing of what's directly inside each
    allowed root -- gives context_gatherer enough of a map to recognize a
    spoken reference like "the mind-map project" or "my desktop" and go
    look there itself, without the user having to speak an exact path the
    way the CLI's --root flag lets them type one."""
    lines = []
    for root in context_roots:
        path = Path(root).expanduser()
        try:
            entries = sorted(p.name for p in path.iterdir() if not p.name.startswith("."))
        except OSError:
            continue
        if not entries:
            continue
        shown = entries[:MAX_ENTRIES_PER_ROOT]
        suffix = f", +{len(entries) - len(shown)} more" if len(entries) > len(shown) else ""
        lines.append(f"- {path}: {', '.join(shown)}{suffix}")
    if not lines:
        return ""
    return "Folders you can read from, and what's directly inside each:\n" + "\n".join(lines)


def _message_with_context(text: str, context_roots: tuple[str, ...]) -> str:
    overview = _context_roots_overview(context_roots)
    if not overview:
        return text
    return f"{overview}\n\n{text}"


def _normalize_mode(raw: object) -> str | None:
    """Phase 21: anything other than exactly "action" or "prompt" is
    treated as the slider's neutral "Auto" position -- a missing field,
    an unrecognized value, or an explicit null/"auto" all fail open to
    today's existing auto-detect behavior rather than erroring."""
    return raw if raw in ("action", "prompt") else None


async def _run_pipeline_turn(
    websocket,
    send_lock: asyncio.Lock,
    text: str,
    session_id: str,
    state: _ConnectionState,
    *,
    is_answer: bool,
    mode: str | None = None,
) -> None:
    """Runs one turn of the pipeline (fresh request or answer to a pending
    clarifying question) and reports the outcome -- shared by the typed
    request/answer path and the spoken-turn path below, since once there's
    text in hand, both follow the exact same logic.

    Phase 20 item A: sends a "stage" message as each pipeline stage's
    first event arrives (runner.py's on_stage callback), so the client
    can show live stage names instead of one static "thinking" the whole
    time -- no token-level streaming involved, just earlier, more
    specific progress signal.

    Phase 21: `mode` ("action" | "prompt" | None, already normalized by
    _normalize_mode) is only consulted for a fresh request, never a
    resume -- a paused run already knows which runner it paused on
    (state.pending.runner_kind) regardless of where the slider is now.
    """
    await _send_json(websocket, send_lock, {"type": "thinking"})

    async def on_stage(stage: str) -> None:
        await _send_json(websocket, send_lock, {"type": "stage", "stage": stage})

    try:
        if is_answer and state.pending is not None:
            result: RunResult = await resume_with_answer(
                text, state.pending, session_id=session_id, on_stage=on_stage
            )
        else:
            # Live-verified bug: prepending the context overview
            # unconditionally made EVERY request fail
            # is_fast_path_request's check (it no longer starts with
            # "open "/"launch "/"start ", and/or exceeds its word-count
            # cap) -- so Phase 19's fast path never actually engaged
            # through this real entry point, only when called directly.
            # A fast-path/Action-mode request skips the overview
            # entirely: it needs no project context by definition
            # (that's the whole premise of routing it around
            # context_gatherer in the first place). Prompt mode always
            # gets the overview -- full context gathering is the point.
            skip_overview = mode == "action" or (mode is None and is_fast_path_request(text))
            message = (
                text if skip_overview else _message_with_context(text, _settings.context_roots)
            )
            result = await run_text(message, session_id=session_id, on_stage=on_stage, mode=mode)
    except ConfigError as exc:
        state.pending = None
        await _send_json(websocket, send_lock, {"type": "error", "message": str(exc)})
        return
    except Exception as exc:  # noqa: BLE001
        logger.exception("Pipeline run failed")
        state.pending = None
        await _send_json(websocket, send_lock, {"type": "error", "message": str(exc)})
        return

    if result.pending is not None:
        state.pending = result.pending
        audio = await _synthesize_base64(result.pending.question)
        payload = {"type": "question", "text": result.pending.question, "audio": audio}
        await _send_json(websocket, send_lock, payload)
    elif result.final_text_source in (EXECUTOR_AGENT_NAME, SMALL_TALK_SOURCE):
        # Phase 20 item B: this text is the executor's own plain-English
        # report of a real action it just took ("I've opened TextEdit for
        # you") -- not a crafted prompt. Speaking the generic "copied to
        # your clipboard" line here was flat-out wrong (and there's
        # nothing prompt-shaped to clipboard-copy), so this gets its own
        # message type: speak what actually happened, copy nothing.
        #
        # Phase 22 small talk shares this exact same handling -- "yes, I
        # can hear you!" is just as much "not a crafted prompt, nothing
        # to clipboard-copy" as a real action's report is, so it reuses
        # the same wire message type rather than inventing a new one the
        # client would handle identically anyway.
        state.pending = None
        audio = await _synthesize_base64(result.final_text or "")
        payload = {"type": "action_complete", "text": result.final_text, "audio": audio}
        await _send_json(websocket, send_lock, payload)
    else:
        state.pending = None
        audio = await _synthesize_base64(FINAL_PROMPT_CONFIRMATION)
        payload = {"type": "final_prompt", "text": result.final_text, "audio": audio}
        await _send_json(websocket, send_lock, payload)


async def _drain_transcription_events(
    websocket,
    send_lock: asyncio.Lock,
    transcriber: LiveTranscriber,
    state: _ConnectionState,
) -> None:
    """Turns the turn's final transcript into a pipeline turn -- mirrors
    cli.py's own voice-mode loop (`async for event in
    transcriber.events()`), just driven by WebSocket audio_* messages
    instead of a local microphone callback.

    Closes the Live session itself right after capturing the final
    transcript, rather than running for the connection's whole life as
    it used to: a dropped-session report was traced to Gemini's own
    idle-connection timeout -- the session used to sit open and idle for
    however long the pipeline then took to answer (now longer, with the
    executor stage's extra model/browser-action calls), reliably
    outlasting whatever idle window Google allows and getting closed
    server-side right as the user tried to speak again. There's nothing
    left to transcribe once the final text is in hand, so there's no
    reason to keep the session alive through that wait -- audio_start
    opens a fresh one for the next turn instead (see its is_open check)."""
    try:
        async for event in transcriber.events():
            if event.is_final and event.text:
                if state.discard_next_transcript:
                    state.discard_next_transcript = False
                    continue
                await transcriber.close()
                await _run_pipeline_turn(
                    websocket,
                    send_lock,
                    event.text,
                    state.voice_session_id,
                    state,
                    is_answer=True,
                    mode=state.mode,
                )
                return
    except TranscriptionError as exc:
        await _send_json(websocket, send_lock, {"type": "error", "message": str(exc)})
    except Exception:  # noqa: BLE001
        logger.exception("Transcription event stream failed")


async def _handle_connection(websocket) -> None:
    state = _ConnectionState()
    send_lock = asyncio.Lock()
    transcriber: LiveTranscriber | None = None
    drain_task: asyncio.Task | None = None
    logger.info("Client connected")

    async def _drop_dead_transcriber() -> None:
        # A TranscriptionError from start_turn/send_audio/end_turn means
        # the underlying Live session is dead (e.g. the server closed it
        # mid-connection with a policy/idle-timeout WS code -- see
        # live_transcriber.py's 1008 handling). Without this, `transcriber`
        # stayed set to that same dead object, so every later audio_start
        # skipped creating a fresh one (it only does that when transcriber
        # is None) and kept retrying the same broken session -- one blip
        # then silently broke voice input for the rest of the connection,
        # until the app was restarted.
        nonlocal transcriber, drain_task
        if drain_task is not None:
            drain_task.cancel()
            drain_task = None
        if transcriber is not None:
            await transcriber.close()
            transcriber = None

    try:
        async for raw_message in websocket:
            try:
                message = json.loads(raw_message)
            except json.JSONDecodeError:
                await _send_json(websocket, send_lock, {"type": "error", "message": "invalid JSON"})
                continue

            message_type = message.get("type")
            session_id = message.get("session_id") or "desktop"

            if message_type in ("request", "answer"):
                await _run_pipeline_turn(
                    websocket,
                    send_lock,
                    message.get("text", ""),
                    session_id,
                    state,
                    is_answer=(message_type == "answer"),
                    mode=_normalize_mode(message.get("mode")),
                )
                continue

            if message_type == "greet":
                audio = await _get_greeting_audio()
                payload = {"type": "greeting", "text": GREETING_TEXT, "audio": audio}
                await _send_json(websocket, send_lock, payload)
                continue

            if message_type == "cancel":
                state.pending = None
                if transcriber is not None and state.turn_open:
                    state.turn_open = False
                    state.discard_next_transcript = True
                    try:
                        await transcriber.end_turn()
                    except TranscriptionError:
                        pass  # best-effort -- cancelling shouldn't itself surface an error
                continue

            if message_type == "audio_start":
                state.voice_session_id = session_id
                state.mode = _normalize_mode(message.get("mode"))
                # Not just "is None" -- _drain_transcription_events now
                # closes the previous turn's session proactively once its
                # final transcript is captured (see its docstring), so a
                # normal, successful prior turn leaves `transcriber` set
                # but no longer open. Reusing it as-is would hit the same
                # dead-session error _drop_dead_transcriber exists for,
                # for no reason -- this opens the fresh one immediately
                # instead, with no error shown at all.
                if transcriber is None or not transcriber.is_open:
                    try:
                        transcriber = LiveTranscriber()
                        await transcriber.open()
                    except TranscriptionError as exc:
                        await _send_json(
                            websocket, send_lock, {"type": "error", "message": str(exc)}
                        )
                        transcriber = None
                        continue
                    drain_task = asyncio.create_task(
                        _drain_transcription_events(websocket, send_lock, transcriber, state)
                    )
                try:
                    await transcriber.start_turn()
                    state.turn_open = True
                except TranscriptionError as exc:
                    await _send_json(websocket, send_lock, {"type": "error", "message": str(exc)})
                    await _drop_dead_transcriber()
                continue

            if message_type == "audio_chunk":
                if transcriber is None:
                    continue  # chunk with no open turn (e.g. a stray late message) -- ignore
                try:
                    await transcriber.send_audio(base64.b64decode(message.get("audio", "")))
                except TranscriptionError as exc:
                    await _send_json(websocket, send_lock, {"type": "error", "message": str(exc)})
                    await _drop_dead_transcriber()
                continue

            if message_type == "audio_end":
                if transcriber is not None:
                    state.turn_open = False
                    try:
                        await transcriber.end_turn()
                    except TranscriptionError as exc:
                        await _send_json(
                            websocket, send_lock, {"type": "error", "message": str(exc)}
                        )
                        await _drop_dead_transcriber()
                continue

            await _send_json(
                websocket,
                send_lock,
                {"type": "error", "message": f"unknown message type {message_type!r}"},
            )
    finally:
        if drain_task is not None:
            drain_task.cancel()
        if transcriber is not None:
            await transcriber.close()
        logger.info("Client disconnected")


async def serve(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    check_credentials(_settings.model)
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
