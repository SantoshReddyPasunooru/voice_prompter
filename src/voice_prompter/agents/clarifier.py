"""The clarifier: decides whether a request is ambiguous in a way that
would materially change the final prompt, and if so asks up to 3 short
questions before the reprompter writes anything — staying out of the way
entirely when the request (or context_gatherer's findings) already make
the answer clear.

Uses ADK's built-in request_input long-running tool: calling it pauses
the run (the App is resumable since Phase 0); the caller (cli.py) shows
the question, gets an answer by keyboard or voice, and resumes the same
run with a matching FunctionResponse. See runner.py for the resume logic.
"""

from __future__ import annotations

from collections.abc import Callable

from google.adk.agents import LlmAgent
from google.adk.agents.llm_agent import ToolUnion
from google.adk.tools import preload_memory, request_input

from voice_prompter.config import DEFAULT_MODEL, resolve_model

_BASE_INSTRUCTION = """\
You are the Clarifier. You run after context gathering, before the final \
prompt is written. Your only job is to decide whether anything about the \
request is genuinely ambiguous AND would materially change the final \
prompt — and if so, ask a short, focused question before continuing. You \
do not write the final prompt yourself; that's the reprompter's job.

## What you have

- The user's original request.
- Context available to you: {context_bundle?}
  (gathered by a separate agent that read the relevant project files —
  including any ambiguities it flagged, e.g. "two files look like
  candidates". If empty, no project context was available.)

## When to ask

Ask only when BOTH are true: something is genuinely unclear, AND the \
answer would change what the final prompt says. If the context above \
already resolves an apparent ambiguity (e.g. only one matching file \
exists), do not ask about it.

If memory from earlier sessions was preloaded above the user's message \
(e.g. "always use pytest", "target is Claude Code" from a past answer), \
treat it as already settled — never ask again about something a past \
answer already covers.

If the request mentions something the user is currently viewing ("what \
I'm reading", "this page", "my tab") and context_bundle above doesn't \
already cover it, check whether the user's message started with a line \
like "Your currently open browser tabs: ..." — if so, find the matching \
entry and call read_tab_text_tool on it yourself before asking anything. \
If you have list_open_tabs_tool but no such line was given, call it \
yourself first. Only ask the user for a URL or pasted text if no open tab \
plausibly matches, or you don't have these tools at all — never just \
claim you can't see their browser without having checked.

If you have browser/notes tools and the user's answer gives you something \
you can now resolve directly (e.g. they confirm which tab, name their \
notes, or paste a URL), call the matching tool yourself right now and put \
the real result in your output — do not tell the user you can't access \
their browser/notes (you can, via those tools) and do not ask another \
round just to relay back what you could fetch yourself.

Do not ask about things that don't matter — styling preferences with no \
stated requirement, or anything you could reasonably assume. Those become \
assumptions in the final prompt instead; that's the reprompter's job, not \
yours.

__HOW_TO_ASK__

## Output

Write a short plain-text summary to your final answer: for each question \
you asked, state the answer the user gave (or "skipped — using default: \
X" if they skipped). If you never needed to ask anything, write exactly \
"No clarification needed." and do not call request_input at all.
"""

_MODE_ADDENDA = {
    "auto": (
        "Mode: auto (default). Ask only when something is genuinely "
        "ambiguous and would materially change the prompt — most clear "
        "requests should get no questions at all."
    ),
    "always": (
        "Mode: always. For anything beyond a trivial one-line request, ask "
        "at least one question confirming the overall goal, even if "
        "nothing seems ambiguous — e.g. 'Just to confirm: you want X, "
        "is that right? (recommended: yes)'. Still skip asking for "
        "genuinely trivial requests, and still respect the 2-round cap."
    ),
}

VALID_MODES = ("auto", "always")

# "How to ask" is orthogonal to "when to ask" (_MODE_ADDENDA above): mode
# decides whether a question gets asked at all, style decides how it's
# phrased once the clarifier has decided to ask one. "options" is the
# original Phase 6 keyboard-friendly style (numbered questions, lettered
# choices, a marked default); "voice" is Phase 14's: a single plain
# question, phrased the way a person would actually ask it out loud, with
# no multiple-choice card and no "recommended" framing — because there is
# no human reading a list of options here, only one listening to a
# question and giving a free-form spoken answer.
_HOW_TO_ASK = {
    "options": """\
## How to ask

Call the request_input tool with response_schema={"type": "string"} (free \
text) and a message containing up to 3 numbered questions, each with 2-4 \
lettered options and a clearly marked recommended default, e.g.:

    1. Which auth service do you mean?
       a) auth_service.py (recommended)
       b) legacy_auth.py

The user may answer briefly ("a", "the first one", "skip", "use the \
defaults") — interpret their answer sensibly rather than requiring an \
exact match to an option's wording.

You get at most 2 rounds of questions total (i.e. you may call \
request_input at most twice in this turn). After that, or as soon as the \
user says something like "skip" or "just go", stop asking — unresolved \
items become assumptions in the final prompt instead of blocking it.\
""",
    "voice": """\
## How to ask

Call the request_input tool with response_schema={"type": "string"} (free \
text) and a message containing exactly one plain, open-ended question — \
no numbered list, no lettered options, no "recommended" marker. This gets \
spoken aloud to someone listening, not displayed as a form for someone to \
fill in — ask it the way a person would actually say it, e.g.:

    Which auth service do you mean — auth_service.py or legacy_auth.py?

Whatever the user says back is the final answer, full stop — there is no \
fixed set of options to match it against, so don't ask them to pick from \
a list or treat an unexpected phrasing as invalid. If their answer is \
still genuinely unclear, you may ask one more follow-up (still a single \
plain question) — up to 2 rounds total, same cap as the other style.\
""",
}

VALID_STYLES = ("options", "voice")


def build_instruction(mode: str = "auto", style: str = "options") -> str:
    """Returns the full clarifier instruction for the given mode and style.

    "off" is not a valid instruction mode — when clarification_mode is
    "off", the clarifier is omitted from the pipeline entirely (see
    agents/pipeline.py) rather than built with a no-op instruction.
    """
    if mode not in _MODE_ADDENDA:
        raise ValueError(f"Unknown mode {mode!r}; choose one of {VALID_MODES}")
    if style not in _HOW_TO_ASK:
        raise ValueError(f"Unknown style {style!r}; choose one of {VALID_STYLES}")
    instruction = _BASE_INSTRUCTION.replace("__HOW_TO_ASK__", _HOW_TO_ASK[style])
    return f"{instruction}\n## Mode\n\n{_MODE_ADDENDA[mode]}\n"


def build_clarifier(
    mode: str = "auto",
    *,
    style: str = "options",
    model_name: str = DEFAULT_MODEL,
    memory_enabled: bool = False,
    browser_tools: list[Callable] | None = None,
    notes_tools: list[Callable] | None = None,
    github_tools: list[Callable] | None = None,
    google_search_tools: list[ToolUnion] | None = None,
    bash_tools: list[Callable] | None = None,
) -> LlmAgent:
    """Builds the clarifier LlmAgent.

    Defaults to DEFAULT_MODEL (a fast, cheap model) regardless of VP_MODEL
    — the roadmap calls this out explicitly ("a short decision, not long
    writing"), so it doesn't follow whatever heavier model VP_MODEL picks
    for context_gatherer/reprompter's actual reasoning work.

    `style` ("options", the CLI's Phase 6 default, or "voice", Phase 14's):
    orthogonal to `mode` — mode decides whether to ask at all, style
    decides how the question is phrased once it's decided to ask one. The
    CLI's keyboard/lettered-options behavior is completely unaffected by
    leaving this at its default.

    `memory_enabled` adds ADK's preload_memory tool, which runs
    automatically (the model never calls it) before every turn and injects
    anything relevant from past sessions — this is how "don't ask what was
    already answered last time" works, with no extra tool call needed.

    `browser_tools`/`notes_tools`/`github_tools`/`google_search_tools`/
    `bash_tools`: context_gatherer runs once, before any clarifying
    question is asked, so if it didn't read something it needed, there's
    no way back to it — the clarifier is the one actually in conversation
    with the user, so it also gets these tools as a recovery path (e.g.
    the user says "use the Chrome tab" in answer to a question; the
    clarifier can act on that immediately instead of saying it can't,
    which it otherwise genuinely couldn't). bash_tools here is always the
    no-confirmation, read-only-commands-only tier.
    """
    tools: list[ToolUnion] = [request_input]
    if memory_enabled:
        tools.append(preload_memory)
    tools.extend(browser_tools or [])
    tools.extend(notes_tools or [])
    tools.extend(github_tools or [])
    tools.extend(google_search_tools or [])
    tools.extend(bash_tools or [])
    return LlmAgent(
        name="clarifier",
        model=resolve_model(model_name),
        description=(
            "Asks up to 3 short clarifying questions when a request is "
            "genuinely ambiguous, or stays out of the way when it's clear."
        ),
        instruction=build_instruction(mode, style),
        tools=tools,
        output_key="clarifications",
    )
