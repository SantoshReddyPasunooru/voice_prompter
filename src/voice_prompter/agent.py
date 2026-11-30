"""Root agent definition, wrapped in a resumable ADK App."""

from __future__ import annotations

from google.adk.apps import App, ResumabilityConfig
from google.adk.apps._configs import EventsCompactionConfig
from google.adk.apps.llm_event_summarizer import LlmEventSummarizer
from google.adk.plugins import ReflectAndRetryToolPlugin

from voice_prompter.agents.pipeline import build_pipeline, find_sub_agent, get_sub_agent
from voice_prompter.agents.reprompter import DEFAULT_MODE
from voice_prompter.config import load_settings, resolve_llm
from voice_prompter.plugins import ScopedAtrGuardrailPlugin
from voice_prompter.tools.safety import AllowList

_settings = load_settings()
_allow_list = AllowList.from_paths(list(_settings.context_roots))

root_agent = build_pipeline(
    _settings.model,
    _allow_list,
    mode=DEFAULT_MODE,
    clarification_mode=_settings.clarification_mode,
    clarifier_style=_settings.clarifier_style,
    browser_enabled=_settings.browser_enabled,
    browser_deny_list=_settings.browser_deny_list,
    notes_enabled=_settings.notes_enabled,
    github_enabled=_settings.integrations["github"],
    google_search_enabled=_settings.integrations["google_search"],
    computer_use_enabled=_settings.integrations["computer_use"],
    bash_tool_enabled=_settings.integrations["bash_tool"],
    memory_enabled=_settings.memory_enabled,
)
context_gatherer = get_sub_agent(root_agent, "context_gatherer")
reprompter = get_sub_agent(root_agent, "reprompter")
# None when clarification_mode == "off", or when neither computer_use nor
# bash_tool is enabled — find_sub_agent (not get_sub_agent) is used
# deliberately since their absence is expected, not an error.
clarifier = find_sub_agent(root_agent, "clarifier")
executor = find_sub_agent(root_agent, "executor")

app = App(
    name="voice_prompter",
    root_agent=root_agent,
    resumability_config=ResumabilityConfig(is_resumable=True),
    plugins=[
        # Blocks a malicious user message or tool argument. The full
        # AtrGuardrailPlugin's before_model_callback also scans context
        # gathered from files, which false-positives on ordinary source
        # code (see plugins.py) — this scoped version drops only that
        # check, keeping the other two.
        ScopedAtrGuardrailPlugin(),
        # Retries a failed tool call (e.g. a file that moved) instead of
        # ending the whole run.
        ReflectAndRetryToolPlugin(),
    ],
    # Keeps long follow-up sessions (Phase 5.6/5.7 — repeated edits reusing
    # the same session) from overflowing the context window: once a turn's
    # prompt tokens hit token_threshold, older events are summarized,
    # keeping only the last event_retention_size raw events in full.
    events_compaction_config=EventsCompactionConfig(
        summarizer=LlmEventSummarizer(llm=resolve_llm(_settings.model)),
        token_threshold=8000,
        event_retention_size=6,
    ),
)
