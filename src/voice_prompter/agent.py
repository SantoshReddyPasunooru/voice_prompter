"""Root agent definition, wrapped in a resumable ADK App."""

from __future__ import annotations

from adk_atr_guardrail import AtrGuardrailPlugin
from google.adk.apps import App, ResumabilityConfig
from google.adk.plugins import ReflectAndRetryToolPlugin

from voice_prompter.agents.reprompter import DEFAULT_MODE, build_reprompter
from voice_prompter.config import load_settings

_settings = load_settings()

root_agent = build_reprompter(_settings.model, mode=DEFAULT_MODE)

app = App(
    name="voice_prompter",
    root_agent=root_agent,
    resumability_config=ResumabilityConfig(is_resumable=True),
    plugins=[
        # Blocks prompt injection and tampered tool arguments before they
        # reach the model or a tool. Matters most once context_gatherer
        # (Phase 2) reads untrusted file content — registered here now so
        # Phase 5's full pipeline doesn't need to remember to add it.
        AtrGuardrailPlugin(),
        # Retries a failed tool call (e.g. a file that moved) instead of
        # ending the whole run.
        ReflectAndRetryToolPlugin(),
    ],
)
