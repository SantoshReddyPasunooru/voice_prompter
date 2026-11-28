"""Root agent definition, wrapped in a resumable ADK App."""

from __future__ import annotations

from google.adk.apps import App, ResumabilityConfig

from voice_prompter.agents.reprompter import DEFAULT_MODE, build_reprompter
from voice_prompter.config import load_settings

_settings = load_settings()

root_agent = build_reprompter(_settings.model, mode=DEFAULT_MODE)

app = App(
    name="voice_prompter",
    root_agent=root_agent,
    resumability_config=ResumabilityConfig(is_resumable=True),
    plugins=[],
)
