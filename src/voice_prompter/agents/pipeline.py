"""Assembles the root pipeline: context_gatherer -> clarifier -> reprompter,
sharing one session so later agents can read earlier ones' output via
ADK's optional state placeholders ({context_bundle?}, {clarifications?} —
see agents/reprompter.py and agents/clarifier.py).

clarifier is omitted entirely when clarification_mode == "off", rather
than built with a no-op instruction — that way an "off" project pays zero
extra latency/cost for it, not just "it won't ask anything."

SequentialAgent is deprecated in the installed ADK version in favor of a
new graph-based Workflow construct ("Workflow cannot yet be used as an
LlmAgent sub-agent" per its own deprecation message) — Workflow is built
for much more complex, multi-branch orchestration than this simple
chain needs, so SequentialAgent is used here; it still works today (only
a DeprecationWarning), but revisit if a future ADK release removes it.

include_contents is left at its default ("default") on reprompter and
clarifier: "none" was tried and rejected on reprompter — it also hides
the original user message from the model, not just the prior sub-agent's
tool-call noise, which would break it entirely (confirmed with a live
test).
"""

from __future__ import annotations

import warnings

from google.adk.agents import LlmAgent, SequentialAgent

from voice_prompter.agents.clarifier import build_clarifier
from voice_prompter.agents.context_gatherer import build_context_gatherer
from voice_prompter.agents.executor import build_executor
from voice_prompter.agents.reprompter import DEFAULT_MODE, build_reprompter
from voice_prompter.config import (
    DEFAULT_BROWSER_DENY_LIST,
    DEFAULT_CLARIFICATION_MODE,
    DEFAULT_CLARIFIER_STYLE,
)
from voice_prompter.tools.bash import build_safe_bash_tools
from voice_prompter.tools.browser_tabs import build_browser_tools
from voice_prompter.tools.github import build_github_tools
from voice_prompter.tools.notes import build_notes_tools
from voice_prompter.tools.safety import AllowList
from voice_prompter.tools.web_search import build_google_search_tools

PIPELINE_NAME = "voice_prompter_pipeline"


def build_pipeline(
    model_name: str,
    allow_list: AllowList,
    *,
    mode: str = DEFAULT_MODE,
    clarification_mode: str = DEFAULT_CLARIFICATION_MODE,
    clarifier_style: str = DEFAULT_CLARIFIER_STYLE,
    browser_enabled: bool = False,
    browser_deny_list: tuple[str, ...] = DEFAULT_BROWSER_DENY_LIST,
    notes_enabled: bool = False,
    github_enabled: bool = False,
    google_search_enabled: bool = False,
    computer_use_enabled: bool = False,
    bash_tool_enabled: bool = False,
    memory_enabled: bool = False,
) -> SequentialAgent:
    """Builds the context_gatherer -> [clarifier] -> reprompter -> [executor]
    pipeline.

    clarifier_style ("options", the CLI default, or "voice", Phase 14's) is
    orthogonal to clarification_mode -- mode decides whether to ask at all,
    style decides how the question is phrased once it's decided to ask.

    browser_enabled/notes_enabled/github_enabled/google_search_enabled gate
    the opt-in, read-only context-source tools (tools/browser_tabs.py,
    tools/notes.py, tools/github.py, tools/web_search.py); all default to
    False here so a bare build_pipeline() call stays exactly the Phase 6
    pipeline — real defaults live in Settings, not here.

    context_gatherer runs once, before any clarifying question, so if it
    didn't read something it needed, there's no way back to it — the same
    browser/notes/github/google_search tools are also given to clarifier
    and reprompter as a recovery path (e.g. the user answers a clarifying
    question with "use the Chrome tab" or a URL; whichever agent is still
    running when that answer arrives can act on it directly instead of
    claiming it can't).

    computer_use_enabled/bash_tool_enabled are different in kind, not just
    another opt-in source: they add a 4th stage (agents/executor.py) that
    can actually take real actions (click, type, submit; run a shell
    command) via a real browser/shell, after the reprompter has written
    the finished prompt. bash_tool_enabled's no-confirmation safe-read
    tier (tools/bash.py's build_safe_bash_tools) is the one exception
    given to the other three agents too, same as every other read-only
    connector; its confirm-everything tier is executor-only, same as
    computer_use.

    This shared instance is built with include_open=False -- live-
    verified bug: "open"/"open -a" is on that safe-read tier's list (not
    a read, but not destructive either), which let context_gatherer
    silently open the very app/file the user asked about while just
    "gathering context," before the executor (whose job is taking that
    action and reporting it) ever got a chance to. The user would see
    the action genuinely happen, but still hear the generic "copied
    your prompt to clipboard" line, since action-attribution only ever
    considers the executor. The executor's own, separate
    build_safe_bash_tools call (inside build_executor) is unaffected --
    opening things is squarely its job.
    """
    browser_tools = build_browser_tools(browser_deny_list) if browser_enabled else None
    notes_tools = build_notes_tools() if notes_enabled else None
    github_tools = build_github_tools(allow_list) if github_enabled else None
    google_search_tools = build_google_search_tools() if google_search_enabled else None
    bash_tools = (
        build_safe_bash_tools(allow_list, include_open=False) if bash_tool_enabled else None
    )

    context_gatherer = build_context_gatherer(
        model_name,
        allow_list,
        browser_tools=browser_tools,
        notes_tools=notes_tools,
        github_tools=github_tools,
        google_search_tools=google_search_tools,
        bash_tools=bash_tools,
    )
    reprompter = build_reprompter(
        model_name,
        mode=mode,
        memory_enabled=memory_enabled,
        browser_tools=browser_tools,
        notes_tools=notes_tools,
        github_tools=github_tools,
        google_search_tools=google_search_tools,
        bash_tools=bash_tools,
        executor_enabled=computer_use_enabled or bash_tool_enabled,
    )

    sub_agents: list[LlmAgent] = [context_gatherer]
    if clarification_mode != "off":
        sub_agents.append(
            build_clarifier(
                clarification_mode,
                style=clarifier_style,
                memory_enabled=memory_enabled,
                browser_tools=browser_tools,
                notes_tools=notes_tools,
                github_tools=github_tools,
                google_search_tools=google_search_tools,
                bash_tools=bash_tools,
            )
        )
    sub_agents.append(reprompter)
    if computer_use_enabled or bash_tool_enabled:
        sub_agents.append(
            build_executor(
                allow_list=allow_list,
                computer_use_enabled=computer_use_enabled,
                bash_tool_enabled=bash_tool_enabled,
            )
        )

    with warnings.catch_warnings():
        # Deliberate, documented choice (see module docstring) — not an
        # oversight, so don't let it spam every test run / CLI invocation.
        warnings.filterwarnings(
            "ignore", message=r".*SequentialAgent is deprecated.*", category=DeprecationWarning
        )
        return SequentialAgent(name=PIPELINE_NAME, sub_agents=sub_agents)


def get_sub_agent(pipeline: SequentialAgent, name: str) -> LlmAgent:
    for agent in pipeline.sub_agents:
        if agent.name == name:
            return agent
    raise ValueError(f"No sub-agent named {name!r} in pipeline {pipeline.name!r}.")


def find_sub_agent(pipeline: SequentialAgent, name: str) -> LlmAgent | None:
    """Like get_sub_agent, but returns None instead of raising — for
    sub-agents that may legitimately be absent, e.g. clarifier when
    clarification_mode == "off"."""
    return next((a for a in pipeline.sub_agents if a.name == name), None)
