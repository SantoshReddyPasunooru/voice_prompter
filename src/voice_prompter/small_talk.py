"""Phase 22 ("Small talk fast path", roadmap_jarvis_ui.md): casual
conversational meta-questions ("can you hear me?", "are you there?",
"hello") don't need the full context_gatherer -> [clarifier] ->
reprompter chain -- that chain exists to craft a *prompt*, which small
talk was never asking for. Live-verified trigger: "can you hear me?"
went through the full pipeline (no fast-path/action match), landed on
context_gatherer, and took long enough that it looked stuck -- all to
eventually answer something a direct "yes, I can hear you" could have
answered instantly.

One cheap, fast model call (gemini-3.1-flash-lite, the same tier Phase
20's Gate 2 classifier uses) does both the "is this small talk" decision
AND generates the reply in a single round trip, rather than a separate
classify-then-generate pair of calls. Fails open (None, falling through
to the normal pipeline) on any classifier error -- a hiccup here must
never silently drop a genuine request, same discipline as Gate 2.

Only consulted for mode=None (the UI slider's neutral "Auto" position)
and only when Phase 19's is_fast_path_request heuristic hasn't already
matched -- see runner.py's run_text. An explicit Action/Prompt mode
selection is the user overriding auto-detection entirely; small talk
isn't a request this phase should second-guess them on.
"""

from __future__ import annotations

import os

from google import genai

MODEL = "gemini-3.1-flash-lite"

_NOT_SMALL_TALK_SENTINEL = "NOT_SMALL_TALK"

_INSTRUCTION = """\
Decide whether the message below is casual small talk or a meta-question \
about you/this assistant itself -- e.g. "can you hear me?", "are you \
there?", "hello", "what's up?", "who are you?", "testing testing" -- as \
opposed to a genuine request asking for a finished prompt or a real \
action (even a very simple one, like "write a haiku" or "open Chrome").

If it IS small talk: reply with a short, natural, direct conversational \
answer -- one or two sentences, plain speech, nothing else.

If it is NOT small talk (a genuine request, however simple): reply with \
EXACTLY the single word {sentinel} and nothing else.

Message:
{text}
"""

_client: genai.Client | None = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    return _client


async def try_small_talk_reply(text: str) -> str | None:
    """Returns a direct conversational reply if `text` is small talk, or
    None to fall through to the normal pipeline unchanged."""
    try:
        response = await _get_client().aio.models.generate_content(
            model=MODEL,
            contents=_INSTRUCTION.format(sentinel=_NOT_SMALL_TALK_SENTINEL, text=text),
        )
    except Exception:  # noqa: BLE001
        return None
    reply = (response.text or "").strip()
    if not reply or reply == _NOT_SMALL_TALK_SENTINEL:
        return None
    return reply
