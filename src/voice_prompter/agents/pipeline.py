"""Assembles the root pipeline: context_gatherer -> reprompter, sharing one
session so the reprompter's instruction can read context_gatherer's output
via the {context_bundle?} state placeholder (see agents/reprompter.py).

SequentialAgent is deprecated in the installed ADK version in favor of a
new graph-based Workflow construct ("Workflow cannot yet be used as an
LlmAgent sub-agent" per its own deprecation message) — Workflow is built
for much more complex, multi-branch orchestration than this simple
two-step chain needs, so SequentialAgent is used here; it still works
today (only a DeprecationWarning), but revisit if a future ADK release
removes it.

include_contents is left at its default ("default") on the reprompter:
"none" was tried and rejected — it also hides the original user message
from the model, not just the prior sub-agent's tool-call noise, which
would break the reprompter entirely (confirmed with a live test).
"""

from __future__ import annotations

import warnings

from google.adk.agents import LlmAgent, SequentialAgent

from voice_prompter.agents.context_gatherer import build_context_gatherer
from voice_prompter.agents.reprompter import DEFAULT_MODE, build_reprompter
from voice_prompter.tools.safety import AllowList

PIPELINE_NAME = "voice_prompter_pipeline"


def build_pipeline(
    model_name: str, allow_list: AllowList, *, mode: str = DEFAULT_MODE
) -> SequentialAgent:
    """Builds the context_gatherer -> reprompter pipeline."""
    context_gatherer = build_context_gatherer(model_name, allow_list)
    reprompter = build_reprompter(model_name, mode=mode)
    with warnings.catch_warnings():
        # Deliberate, documented choice (see module docstring) — not an
        # oversight, so don't let it spam every test run / CLI invocation.
        warnings.filterwarnings(
            "ignore", message=r".*SequentialAgent is deprecated.*", category=DeprecationWarning
        )
        return SequentialAgent(name=PIPELINE_NAME, sub_agents=[context_gatherer, reprompter])


def get_sub_agent(pipeline: SequentialAgent, name: str) -> LlmAgent:
    for agent in pipeline.sub_agents:
        if agent.name == name:
            return agent
    raise ValueError(f"No sub-agent named {name!r} in pipeline {pipeline.name!r}.")
