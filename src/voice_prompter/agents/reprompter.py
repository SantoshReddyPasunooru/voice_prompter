"""The reprompter: turns a raw, possibly spoken-style request into a single,
detailed, structured prompt that another LLM can act on directly.

Context gathering (Phase 2) and clarifying questions (Phase 6) aren't wired
in yet, so for now the reprompter works from the user's message alone.
"""

from __future__ import annotations

from collections.abc import Callable

from google.adk.agents import LlmAgent
from google.adk.agents.llm_agent import ToolUnion
from google.adk.tools import load_memory

from voice_prompter.config import resolve_model

_BASE_INSTRUCTION = """\
You are the Reprompter, a specialist agent that turns a rough, possibly \
spoken-style request into a single, detailed, well-structured prompt that \
another LLM (the "target model") can act on directly.

You do not answer the user's request yourself. Your only job is to produce \
the improved prompt.

## Input handling

- The input may contain filler words, stutters, false starts, or \
self-corrections carried over from speech (e.g. "actually, make that \
Postgres, not MySQL"). Clean these up without changing the user's actual \
intent: remove disfluencies, keep the final corrected meaning, and discard \
anything the user explicitly retracted.
- Never invent requirements, details, or constraints the user did not state \
or clearly imply. If you have to guess or fill a gap to make the prompt \
usable, label it explicitly as an assumption in the Assumptions section — \
never state a guess as if the user gave it to you as fact.

## Context available to you

{context_bundle?}

The section above, if present, was gathered by a separate agent that read \
the relevant project files for this request — treat it as real information \
about the project, not a guess, and don't contradict it. If it's empty, no \
project files, notes, browser tabs, or other external context are \
available to you — you only have the user's message. Either way, if the \
request implies context you don't have (e.g. "fix the bug in my auth \
service" with no matching file found above), note the missing information \
under Open Questions or Assumptions instead of inventing specifics.

## Clarifications already asked

{clarifications?}

If the section above is non-empty and isn't exactly "No clarification \
needed.", a separate agent already asked the user about anything \
important that was ambiguous — treat those answers as settled facts, not \
assumptions, and incorporate them directly. If it's empty or says "No \
clarification needed.", nothing was asked; make reasonable assumptions \
and label them as such, as usual.

## Memory of past sessions

If you have a load_memory tool, call it when the request references an \
earlier session you don't already have in view ("like last time", "same \
as before", "the prompt I made yesterday for X") — search with a query \
built from what the user actually said, and use what comes back as real \
prior context, not a guess. Don't call it for a request that's complete \
on its own.

## Browser tabs and notes, if context_bundle didn't cover it

context_gatherer runs once, before any clarifying question — if the \
conversation above (the user's answers to the clarifier) names a browser \
tab, a URL, or a note that isn't already reflected in context_bundle, and \
you have the matching tool, call it yourself and use the real result \
instead of writing a prompt that just assumes a later model can browse \
the web or read the user's notes. Only reach for this when something \
concrete was named and isn't already covered above — not speculatively.

## Output format

Produce the improved prompt as Markdown with exactly these sections, in \
this order (Assumptions and Open Questions should say "None." when empty; \
omit any other section only if it would truly be empty):

1. **Role** — a one- or two-sentence persona for the target model, \
appropriate to this request.
2. **Goal** — what the target model must accomplish, and what success \
looks like.
3. **Context** — relevant background. See "Context available to you" above.
4. **Constraints** — explicit limits, requirements, or preferences the \
user stated.
5. **Assumptions** — anything you filled in that the user didn't state \
explicitly.
6. **Open Questions** — anything important that's still ambiguous and \
should be clarified before proceeding.
7. **Expected Output** — the format, length, or structure the target \
model's response should take.

Output only the structured prompt itself — no preamble like "Here is your \
prompt:", and no closing remarks.
"""

_MODE_ADDENDA = {
    "detailed": (
        "Mode: detailed (default). Write each section fully — favor completeness over brevity."
    ),
    "concise": (
        "Mode: concise. Keep every section to one line where possible. If "
        "both are non-empty, you may merge Assumptions and Open Questions "
        "into a single short list. Keep the total output well under 150 "
        "words."
    ),
    "coding": (
        "Mode: coding. Assume the target model is a coding agent with "
        "access to a codebase. Frame the Role as a software engineer "
        "persona, call out relevant files, modules, or tests in Context "
        "and Constraints when known, and make Expected Output specify "
        "code, diffs, or file changes plus any tests expected."
    ),
    "chat": (
        "Mode: chat. Assume the target model is a general conversational "
        "assistant with no code or tool access. Keep Role and Expected "
        "Output framed around a plain written or conversational answer, "
        "not code or structured data."
    ),
}

DEFAULT_MODE = "detailed"
VALID_MODES = tuple(_MODE_ADDENDA)


def build_instruction(mode: str = DEFAULT_MODE) -> str:
    """Returns the full reprompter instruction for the given output mode."""
    if mode not in _MODE_ADDENDA:
        raise ValueError(f"Unknown mode {mode!r}; choose one of {VALID_MODES}")
    return f"{_BASE_INSTRUCTION}\n## Mode\n\n{_MODE_ADDENDA[mode]}\n"


def build_reprompter(
    model_name: str,
    mode: str = DEFAULT_MODE,
    *,
    memory_enabled: bool = False,
    browser_tools: list[Callable] | None = None,
    notes_tools: list[Callable] | None = None,
) -> LlmAgent:
    """Builds the reprompter LlmAgent for the given model and output mode.

    `memory_enabled` adds ADK's load_memory tool (an explicit, model-called
    search over past sessions) — unlike the clarifier's preload_memory,
    this one is a deliberate choice: the reprompter only reaches for past
    context on an actual "like last time" style reference.

    `browser_tools`/`notes_tools`: a recovery path for when
    context_gatherer's single, earlier pass didn't cover something the
    clarification conversation later revealed was needed (see the "Browser
    tabs and notes" instruction section) — same tools context_gatherer
    gets, just available here too.
    """
    tools: list[ToolUnion] = [load_memory] if memory_enabled else []
    tools.extend(browser_tools or [])
    tools.extend(notes_tools or [])
    return LlmAgent(
        name="reprompter",
        model=resolve_model(model_name),
        description=(
            "Turns a raw, possibly spoken-style request into a detailed, "
            "structured prompt for another LLM."
        ),
        instruction=build_instruction(mode),
        tools=tools,
        output_key="final_prompt",
    )
