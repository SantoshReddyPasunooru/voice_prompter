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


def test_clarifier_style_defaults_to_options(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list)
    clarifier = get_sub_agent(pipeline, "clarifier")
    assert "lettered options" in clarifier.instruction


def test_clarifier_style_voice_reaches_the_clarifier_agent(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, clarifier_style="voice")
    clarifier = get_sub_agent(pipeline, "clarifier")
    assert "exactly one plain, open-ended question" in clarifier.instruction
    assert "a)" not in clarifier.instruction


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


def test_browser_enabled_gives_clarifier_a_recovery_path(allow_list):
    # context_gatherer runs once, before clarification -- clarifier also
    # gets the browser tools so it can act on an answer like "use the
    # Chrome tab" instead of claiming it can't.
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, browser_enabled=True)
    clarifier = get_sub_agent(pipeline, "clarifier")
    assert len(clarifier.tools) == 1 + 3  # request_input + 3 browser tools


def test_notes_enabled_gives_clarifier_a_recovery_path(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, notes_enabled=True)
    clarifier = get_sub_agent(pipeline, "clarifier")
    assert len(clarifier.tools) == 1 + 1  # request_input + search_notes


def test_browser_enabled_gives_reprompter_a_recovery_path(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, browser_enabled=True)
    reprompter = get_sub_agent(pipeline, "reprompter")
    assert len(reprompter.tools) == 3


def test_notes_enabled_gives_reprompter_a_recovery_path(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, notes_enabled=True)
    reprompter = get_sub_agent(pipeline, "reprompter")
    assert len(reprompter.tools) == 1


def test_github_enabled_adds_one_tool_to_context_gatherer(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, github_enabled=True)
    context_gatherer = get_sub_agent(pipeline, "context_gatherer")
    assert len(context_gatherer.tools) == 4 + 1


def test_github_enabled_gives_clarifier_a_recovery_path(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, github_enabled=True)
    clarifier = get_sub_agent(pipeline, "clarifier")
    assert len(clarifier.tools) == 1 + 1  # request_input + list_github_issues_and_prs


def test_github_enabled_gives_reprompter_a_recovery_path(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, github_enabled=True)
    reprompter = get_sub_agent(pipeline, "reprompter")
    assert len(reprompter.tools) == 1


def test_google_search_enabled_adds_one_tool_to_context_gatherer(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, google_search_enabled=True)
    context_gatherer = get_sub_agent(pipeline, "context_gatherer")
    assert len(context_gatherer.tools) == 4 + 1


def test_google_search_enabled_gives_clarifier_a_recovery_path(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, google_search_enabled=True)
    clarifier = get_sub_agent(pipeline, "clarifier")
    assert len(clarifier.tools) == 1 + 1  # request_input + google_search


def test_google_search_enabled_gives_reprompter_a_recovery_path(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, google_search_enabled=True)
    reprompter = get_sub_agent(pipeline, "reprompter")
    assert len(reprompter.tools) == 1


def test_google_search_tool_bypasses_the_multi_tools_limit(allow_list):
    # Required for it to coexist with the other custom function tools these
    # agents already have -- ADK's built-in tools don't mix with custom
    # ones by default.
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, google_search_enabled=True)
    context_gatherer = get_sub_agent(pipeline, "context_gatherer")
    search_tool = next(
        t for t in context_gatherer.tools if getattr(t, "name", "") == "google_search"
    )
    assert search_tool.bypass_multi_tools_limit is True


def test_context_gatherer_clarifier_reprompter_share_browser_and_notes_tools(allow_list):
    # Not just "same count" -- the exact same tool callables, so enabling
    # one of these never has to be wired into three places separately.
    pipeline = build_pipeline(
        "gemini-3.1-flash-lite",
        allow_list,
        browser_enabled=True,
        notes_enabled=True,
        github_enabled=True,
    )
    context_gatherer = get_sub_agent(pipeline, "context_gatherer")
    clarifier = get_sub_agent(pipeline, "clarifier")
    reprompter = get_sub_agent(pipeline, "reprompter")

    shared_tool_names = {
        "list_open_tabs_tool",
        "read_tab_text_tool",
        "fetch_url_text_tool",
        "search_notes_tool",
        "list_github_issues_and_prs_tool",
    }
    cg_tools = {t.__name__ for t in context_gatherer.tools if t.__name__ in shared_tool_names}
    clarifier_tools = {
        t.__name__ for t in clarifier.tools if getattr(t, "__name__", "") in shared_tool_names
    }
    reprompter_tools = {
        t.__name__ for t in reprompter.tools if getattr(t, "__name__", "") in shared_tool_names
    }
    assert cg_tools == clarifier_tools == reprompter_tools == shared_tool_names
