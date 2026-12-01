"""Phase 19 fast-path dispatch (roadmap_jarvis_ui.md, "Action layer"): a
request that's clearly just "open something" doesn't need the full
context_gatherer -> clarifier -> reprompter chain at all -- that pipeline
exists to craft a *prompt*, which a bare "open Spotify" was never asking
for. runner.py routes a matching request straight to a lightweight,
standalone executor call instead.

A zero-cost, deterministic pattern match, not a model call -- the whole
point is paying nothing extra for the common case (unlike Phase 20's
_needs_executor, which runs AFTER the full pipeline has already produced
a final_prompt worth paying a small classifier call to protect; here
there's no pipeline run yet to amortize that cost against).

Conservative on purpose: a daily task phrased unusually just falls
through to the full pipeline (slower, but correct) -- a false negative
here is a performance miss, not a bug. A false positive (misrouting a
real prompt-crafting request into the narrow executor-only path, which
skips project context/clarification entirely) would be a real
correctness problem, so the patterns stay narrow rather than broad.
Currently covers only what's actually implementable today with existing
tools (open_application_tool, computer_use) -- the system-controls/
clipboard/screenshot catalog items from the roadmap need their own tools
built first (tracked as separate Phase 19 subtasks) before they can be
added here too.
"""

from __future__ import annotations

_FAST_PATH_PREFIXES = ("open ", "launch ", "start ")

# A daily task phrased with one of these is no longer a single, simple
# action -- treat it as needing the full pipeline instead of guessing.
_MULTI_STEP_MARKERS = (
    " and ",
    " then ",
    " after ",
    " before ",
    " then,",
    ", then",
    ", and",
    " so that",
    " so i can",
)

_MAX_WORDS = 14


def is_fast_path_request(text: str) -> bool:
    """True only for a short, single "open/launch/start X" request with
    no sign of a second step attached."""
    normalized = " ".join(text.strip().lower().split())
    if not normalized:
        return False
    if not normalized.startswith(_FAST_PATH_PREFIXES):
        return False
    if len(normalized.split()) > _MAX_WORDS:
        return False
    return not any(marker in normalized for marker in _MULTI_STEP_MARKERS)
