import pytest

from voice_prompter.agents.pipeline import (
    PIPELINE_NAME,
    build_pipeline,
    find_sub_agent,
    get_sub_agent,
)
from voice_prompter.tools.safety import AllowList


@pytest.fixture
def allow_list(tmp_path):
    return AllowList.from_paths([str(tmp_path)])


@pytest.fixture(autouse=True)
def _fake_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")


def test_build_pipeline_default_includes_clarifier_in_order(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list)
    assert pipeline.name == PIPELINE_NAME
    assert [a.name for a in pipeline.sub_agents] == ["context_gatherer", "clarifier", "reprompter"]


def test_build_pipeline_clarification_off_omits_clarifier(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, clarification_mode="off")
    assert [a.name for a in pipeline.sub_agents] == ["context_gatherer", "reprompter"]


def test_build_pipeline_clarification_always_still_three_agents(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, clarification_mode="always")
    assert [a.name for a in pipeline.sub_agents] == ["context_gatherer", "clarifier", "reprompter"]


def test_reprompter_sub_agent_uses_default_include_contents(allow_list):
    # "none" was tried and rejected (see pipeline.py) -- it also hides the
    # original user message, not just the prior sub-agent's tool-call noise.
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list)
    reprompter = get_sub_agent(pipeline, "reprompter")
    assert reprompter.include_contents == "default"


def test_get_sub_agent_finds_by_name(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list)
    assert get_sub_agent(pipeline, "reprompter").name == "reprompter"
    assert get_sub_agent(pipeline, "context_gatherer").name == "context_gatherer"
    assert get_sub_agent(pipeline, "clarifier").name == "clarifier"


def test_get_sub_agent_unknown_name_raises(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list)
    with pytest.raises(ValueError, match="nonexistent"):
        get_sub_agent(pipeline, "nonexistent")


def test_find_sub_agent_returns_none_when_clarifier_off(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, clarification_mode="off")
    assert find_sub_agent(pipeline, "clarifier") is None


def test_find_sub_agent_returns_agent_when_present(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list)
    assert find_sub_agent(pipeline, "clarifier") is not None


def test_browser_disabled_by_default_context_gatherer_has_four_tools(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list)
    context_gatherer = get_sub_agent(pipeline, "context_gatherer")
    assert len(context_gatherer.tools) == 4


def test_browser_enabled_adds_three_tools_to_context_gatherer(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, browser_enabled=True)
    context_gatherer = get_sub_agent(pipeline, "context_gatherer")
    assert len(context_gatherer.tools) == 4 + 3


def test_notes_enabled_adds_one_tool_to_context_gatherer(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, notes_enabled=True)
    context_gatherer = get_sub_agent(pipeline, "context_gatherer")
    assert len(context_gatherer.tools) == 4 + 1


def test_browser_and_notes_enabled_together(allow_list):
    pipeline = build_pipeline(
        "gemini-3.1-flash-lite", allow_list, browser_enabled=True, notes_enabled=True
    )
    context_gatherer = get_sub_agent(pipeline, "context_gatherer")
    assert len(context_gatherer.tools) == 4 + 3 + 1


def test_memory_disabled_by_default_reprompter_has_no_tools(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list)
    reprompter = get_sub_agent(pipeline, "reprompter")
    assert len(reprompter.tools) == 0


def test_memory_enabled_adds_load_memory_to_reprompter(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, memory_enabled=True)
    reprompter = get_sub_agent(pipeline, "reprompter")
    assert len(reprompter.tools) == 1


def test_memory_enabled_adds_preload_memory_to_clarifier(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, memory_enabled=True)
    clarifier = get_sub_agent(pipeline, "clarifier")
    # request_input is always present; memory_enabled adds preload_memory.
    assert len(clarifier.tools) == 2
