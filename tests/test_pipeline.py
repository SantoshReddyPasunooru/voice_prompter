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


def test_computer_use_disabled_by_default_three_agents(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list)
    assert [a.name for a in pipeline.sub_agents] == ["context_gatherer", "clarifier", "reprompter"]


def test_computer_use_enabled_adds_executor_as_fourth_stage(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, computer_use_enabled=True)
    assert [a.name for a in pipeline.sub_agents] == [
        "context_gatherer",
        "clarifier",
        "reprompter",
        "executor",
    ]


def test_computer_use_enabled_does_not_touch_the_other_three_agents_tools(allow_list):
    # computer_use is action-taking, not read-only like every other
    # connector -- it must not be handed to context_gatherer/clarifier/
    # reprompter the way browser/notes/github/google_search are.
    without = build_pipeline("gemini-3.1-flash-lite", allow_list)
    with_executor = build_pipeline("gemini-3.1-flash-lite", allow_list, computer_use_enabled=True)
    for name in ("context_gatherer", "clarifier", "reprompter"):
        assert len(get_sub_agent(with_executor, name).tools) == len(
            get_sub_agent(without, name).tools
        )


def test_bash_tool_enabled_adds_executor_as_fourth_stage(allow_list):
    # bash_tool alone (no computer_use) must still add the executor stage
    # -- it's an "OR", not requiring both.
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, bash_tool_enabled=True)
    assert [a.name for a in pipeline.sub_agents] == [
        "context_gatherer",
        "clarifier",
        "reprompter",
        "executor",
    ]


def test_bash_tool_enabled_adds_the_safe_tool_to_context_gatherer(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, bash_tool_enabled=True)
    context_gatherer = get_sub_agent(pipeline, "context_gatherer")
    assert len(context_gatherer.tools) == 4 + 1


def test_bash_tool_enabled_gives_clarifier_the_safe_tool_too(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, bash_tool_enabled=True)
    clarifier = get_sub_agent(pipeline, "clarifier")
    assert len(clarifier.tools) == 1 + 1  # request_input + run_safe_bash_tool


def test_bash_tool_enabled_gives_reprompter_the_safe_tool_too(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, bash_tool_enabled=True)
    reprompter = get_sub_agent(pipeline, "reprompter")
    assert len(reprompter.tools) == 1


def test_context_gatherers_shared_bash_tool_cannot_open_anything(allow_list, tmp_path):
    # Live-verified bug: context_gatherer's own tool call could open the
    # very app the user asked about while "just gathering context,"
    # before the executor -- whose job is taking the action and
    # reporting it -- ever ran. Its shared instance must refuse "open".
    # Never reaches subprocess.run (rejected before that point), so no
    # mocking needed -- unlike the executor's own instance below.
    pipeline = build_pipeline(
        "gemini-3.1-flash-lite", allow_list, bash_tool_enabled=True, computer_use_enabled=True
    )
    context_gatherer = get_sub_agent(pipeline, "context_gatherer")
    run_safe_bash_tool = next(
        t for t in context_gatherer.tools if t.__name__ == "run_safe_bash_tool"
    )
    result = run_safe_bash_tool("open -a TextEdit", str(tmp_path))
    assert "error" in result


def test_executors_own_bash_tool_can_still_open_things(allow_list, tmp_path, monkeypatch):
    # subprocess.run is mocked -- this must NOT actually open a real app
    # during a test run.
    import voice_prompter.tools.bash as bash_module

    class _FakeResult:
        returncode = 0
        stdout = ""
        stderr = ""

    monkeypatch.setattr(bash_module.subprocess, "run", lambda *a, **k: _FakeResult())
    pipeline = build_pipeline(
        "gemini-3.1-flash-lite", allow_list, bash_tool_enabled=True, computer_use_enabled=True
    )
    executor = get_sub_agent(pipeline, "executor")
    run_safe_bash_tool = next(
        t for t in executor.tools if getattr(t, "__name__", None) == "run_safe_bash_tool"
    )
    result = run_safe_bash_tool("open -a TextEdit", str(tmp_path))
    assert "error" not in result


def test_bash_tool_enabled_executor_has_both_tiers(allow_list):
    # request_input + build_app_tools (3) + build_system_control_tools
    # (11) + run_safe_bash_tool + execute_bash, no computer_use toolset
    # since computer_use_enabled defaults False here.
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list, bash_tool_enabled=True)
    executor = get_sub_agent(pipeline, "executor")
    assert len(executor.tools) == 17
    tool_names = {getattr(t, "name", None) or getattr(t, "__name__", None) for t in executor.tools}
    assert tool_names == {
        "adk_request_input",
        "open_application_tool",
        "activate_app",
        "quit_app",
        "get_battery_status",
        "get_volume",
        "set_volume",
        "set_mute",
        "get_wifi_status",
        "set_wifi_power",
        "sleep_display",
        "lock_screen",
        "take_desktop_screenshot",
        "copy_text_to_clipboard",
        "read_clipboard_text",
        "run_safe_bash_tool",
        "execute_bash",
    }


def test_computer_use_and_bash_tool_together_give_executor_everything(allow_list):
    pipeline = build_pipeline(
        "gemini-3.1-flash-lite",
        allow_list,
        computer_use_enabled=True,
        bash_tool_enabled=True,
    )
    executor = get_sub_agent(pipeline, "executor")
    # request_input (1) + computer_use toolset (1) + build_app_tools (3)
    # + build_system_control_tools (11) + run_safe_bash_tool (1) +
    # execute_bash (1) = 18
    assert len(executor.tools) == 18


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
