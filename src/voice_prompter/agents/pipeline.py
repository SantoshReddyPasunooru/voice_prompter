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
from voice_prompter.agents.reprompter import DEFAULT_MODE, build_reprompter
from voice_prompter.config import DEFAULT_CLARIFICATION_MODE
from voice_prompter.tools.safety import AllowList

PIPELINE_NAME = "voice_prompter_pipeline"


def build_pipeline(
    model_name: str,
    allow_list: AllowList,
    *,
    mode: str = DEFAULT_MODE,
    clarification_mode: str = DEFAULT_CLARIFICATION_MODE,
) -> SequentialAgent:
    """Builds the context_gatherer -> [clarifier] -> reprompter pipeline."""
    context_gatherer = build_context_gatherer(model_name, allow_list)
    reprompter = build_reprompter(model_name, mode=mode)

    sub_agents: list[LlmAgent] = [context_gatherer]
    if clarification_mode != "off":
        sub_agents.append(build_clarifier(clarification_mode))
    sub_agents.append(reprompter)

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
