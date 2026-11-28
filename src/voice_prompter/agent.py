"""Root agent definition, wrapped in a resumable ADK App.

Phase 1 replaces the placeholder instruction with the real reprompter.
"""

from __future__ import annotations

from google.adk.agents import LlmAgent
from google.adk.apps import App, ResumabilityConfig

from voice_prompter.config import load_settings, resolve_model

_settings = load_settings()

root_agent = LlmAgent(
    name="voice_prompter",
    model=resolve_model(_settings.model),
    description="Placeholder root agent for the voice prompter pipeline.",
    instruction=("You are the Voice Prompter placeholder agent. Reply in one or two sentences."),
)

app = App(
    name="voice_prompter",
    root_agent=root_agent,
    resumability_config=ResumabilityConfig(is_resumable=True),
    plugins=[],
)
