from types import SimpleNamespace

import pytest
from google.adk.agents import LlmAgent

from voice_prompter.agents.executor import (
    _ACTION_COUNT_KEY,
    _BUDGET_EXCEEDED_RESPONSE,
    _MAX_ACTIONS_PER_TURN,
    _TOOL_CATEGORY_KEY,
    _enforce_action_budget,
    _reset_action_budget,
    build_executor,
)
from voice_prompter.tools.safety import AllowList


@pytest.fixture
def allow_list(tmp_path):
    return AllowList.from_paths([str(tmp_path)])


class _FakeContext:
    def __init__(self, state: dict | None = None) -> None:
        self.state = state if state is not None else {}


class _FakeTool:
    def __init__(self, name: str) -> None:
        self.name = name


def test_build_executor_returns_an_llm_agent():
    agent = build_executor()
    assert isinstance(agent, LlmAgent)
    assert agent.name == "executor"


def test_build_executor_has_request_input_and_computer_use_tools():
    agent = build_executor()
    assert len(agent.tools) == 2


def test_build_executor_wires_the_action_budget_callbacks():
    agent = build_executor()
    assert agent.before_agent_callback is _reset_action_budget
    assert agent.before_tool_callback is _enforce_action_budget


def test_reset_action_budget_zeroes_the_counter():
    ctx = _FakeContext(state={_ACTION_COUNT_KEY: 99})
    _reset_action_budget(ctx)
    assert ctx.state[_ACTION_COUNT_KEY] == 0


def test_enforce_action_budget_ignores_request_input_calls():
    # request_input is the safety mechanism, not an action -- it must
    # never count against the budget, no matter how many times it's
    # called or what the counter already reads.
    ctx = _FakeContext(state={_ACTION_COUNT_KEY: _MAX_ACTIONS_PER_TURN})
    result = _enforce_action_budget(_FakeTool("adk_request_input"), {}, ctx)
    assert result is None
    assert ctx.state[_ACTION_COUNT_KEY] == _MAX_ACTIONS_PER_TURN


def test_enforce_action_budget_allows_calls_within_budget():
    ctx = _FakeContext()
    for _ in range(_MAX_ACTIONS_PER_TURN):
        result = _enforce_action_budget(_FakeTool("click"), {}, ctx)
        assert result is None
    assert ctx.state[_ACTION_COUNT_KEY] == _MAX_ACTIONS_PER_TURN


def test_enforce_action_budget_blocks_once_exceeded():
    ctx = _FakeContext(state={_ACTION_COUNT_KEY: _MAX_ACTIONS_PER_TURN})
    result = _enforce_action_budget(_FakeTool("click"), {}, ctx)
    assert result == _BUDGET_EXCEEDED_RESPONSE


def test_enforce_action_budget_stays_blocked_on_further_calls():
    # Once over budget, every subsequent action call keeps getting the
    # same error back -- it's a hard stop, not a one-time warning the
    # model could sidestep by trying a different action next.
    ctx = _FakeContext(state={_ACTION_COUNT_KEY: _MAX_ACTIONS_PER_TURN + 5})
    result = _enforce_action_budget(_FakeTool("navigate"), {}, ctx)
    assert result == _BUDGET_EXCEEDED_RESPONSE


def test_enforce_action_budget_counts_different_action_names_together():
    # The budget is a single shared pool across all browser actions, not
    # a per-action-type allowance.
    ctx = _FakeContext()
    _enforce_action_budget(_FakeTool("navigate"), {}, ctx)
    _enforce_action_budget(_FakeTool("click"), {}, ctx)
    _enforce_action_budget(_FakeTool("type_text"), {}, ctx)
    assert ctx.state[_ACTION_COUNT_KEY] == 3


@pytest.mark.parametrize("tool_name", ["run_safe_bash_tool", "execute_bash"])
def test_enforce_action_budget_ignores_bash_tool_calls(tool_name):
    # run_safe_bash_tool is read-only; execute_bash already confirms every
    # command itself -- neither should count against the browser-action
    # budget, same as request_input.
    ctx = _FakeContext(state={_ACTION_COUNT_KEY: _MAX_ACTIONS_PER_TURN})
    result = _enforce_action_budget(_FakeTool(tool_name), {}, ctx)
    assert result is None
    assert ctx.state[_ACTION_COUNT_KEY] == _MAX_ACTIONS_PER_TURN


def test_build_executor_with_bash_only_omits_computer_use_toolset(allow_list):
    agent = build_executor(
        allow_list=allow_list, computer_use_enabled=False, bash_tool_enabled=True
    )
    assert len(agent.tools) == 3  # request_input + run_safe_bash_tool + execute_bash


def test_build_executor_with_neither_enabled_has_only_request_input(allow_list):
    agent = build_executor(
        allow_list=allow_list, computer_use_enabled=False, bash_tool_enabled=False
    )
    assert len(agent.tools) == 1


def test_build_executor_bash_tool_enabled_without_allow_list_adds_nothing():
    # bash_tool_enabled=True is meaningless without a root to scope the
    # shell's workspace to -- must not error, just skip the bash tools.
    agent = build_executor(allow_list=None, computer_use_enabled=False, bash_tool_enabled=True)
    assert len(agent.tools) == 1


def test_enforce_action_budget_locks_to_bash_after_first_bash_call():
    # Regression test: live testing showed a pure "open my project in
    # Cursor" request (correctly handled via run_safe_bash_tool) ALSO
    # spawned a Playwright browser window the task never asked for --
    # the instruction alone didn't reliably stop it, so this locks the
    # turn to whichever category is used first.
    ctx = _FakeContext()
    assert _enforce_action_budget(_FakeTool("run_safe_bash_tool"), {}, ctx) is None
    assert ctx.state[_TOOL_CATEGORY_KEY] == "bash"
    result = _enforce_action_budget(_FakeTool("open_web_browser"), {}, ctx)
    assert result is not None
    assert "already used bash" in result["error"]
    assert "also use browser" in result["error"]


def test_enforce_action_budget_locks_to_browser_after_first_browser_call():
    ctx = _FakeContext()
    assert _enforce_action_budget(_FakeTool("navigate"), {}, ctx) is None
    assert ctx.state[_TOOL_CATEGORY_KEY] == "browser"
    result = _enforce_action_budget(_FakeTool("execute_bash"), {}, ctx)
    assert result is not None
    assert "already used browser" in result["error"]
    assert "also use bash" in result["error"]


def test_enforce_action_budget_allows_repeated_calls_within_the_same_category():
    ctx = _FakeContext()
    assert _enforce_action_budget(_FakeTool("run_safe_bash_tool"), {}, ctx) is None
    assert _enforce_action_budget(_FakeTool("execute_bash"), {}, ctx) is None
    assert _enforce_action_budget(_FakeTool("run_safe_bash_tool"), {}, ctx) is None


def test_enforce_action_budget_request_input_never_locks_a_category():
    # request_input is exempt entirely -- calling it first must not lock
    # out either real category afterward.
    ctx = _FakeContext()
    assert _enforce_action_budget(_FakeTool("adk_request_input"), {}, ctx) is None
    assert ctx.state.get(_TOOL_CATEGORY_KEY) is None
    assert _enforce_action_budget(_FakeTool("click"), {}, ctx) is None


def test_reset_action_budget_clears_the_category_lock():
    ctx = _FakeContext(state={_TOOL_CATEGORY_KEY: "bash"})
    _reset_action_budget(ctx)
    assert ctx.state[_TOOL_CATEGORY_KEY] is None
    # A fresh turn must allow either category again, not stay locked to
    # whatever the previous turn used.
    assert _enforce_action_budget(_FakeTool("navigate"), {}, ctx) is None


def test_reset_action_budget_runs_on_a_real_context_like_object():
    # Smoke test against something closer to ADK's real state proxy
    # (dict-like, not a plain dict subclass) than _FakeContext's bare dict.
    ctx = SimpleNamespace(state={})
    _reset_action_budget(ctx)
    assert ctx.state[_ACTION_COUNT_KEY] == 0
