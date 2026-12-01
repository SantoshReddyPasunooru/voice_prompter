from types import SimpleNamespace

import pytest
from google.adk.agents import LlmAgent

from voice_prompter.agents.executor import (
    _ACTION_COUNT_KEY,
    _BUDGET_EXCEEDED_RESPONSE,
    _MAX_ACTIONS_PER_TURN,
    _OPENING_SCREENSHOT_BLOCK_RESPONSE,
    _TOOL_CATEGORY_KEY,
    _enforce_action_budget,
    _gate_or_reset_executor,
    _hostname_brand_slug,
    _installed_app_navigate_block,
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


def test_build_executor_has_request_input_computer_use_and_app_tools():
    # bash_tool_enabled defaults to True, and open_application_tool/the
    # system-control tools don't need an allow_list -- so a bare
    # build_executor() call now includes all of them too, alongside
    # request_input and the computer_use toolset: request_input (1) +
    # computer_use toolset (1) + build_app_tools (3) +
    # build_system_control_tools (11) = 16.
    agent = build_executor()
    assert len(agent.tools) == 16


def test_build_executor_instruction_prefers_dedicated_tools_over_shell_equivalents():
    # Live-verified bug: the model reflexively reached for `pmset -g
    # batt` via run_safe_bash_tool instead of the dedicated
    # get_battery_status tool, got blocked (pmset isn't safe-listed),
    # and gave up instead of retrying with the actual tool available.
    agent = build_executor()
    assert "get_battery_status" in agent.instruction
    assert "ALWAYS use these instead of improvising" in agent.instruction


def test_build_executor_wires_the_action_budget_callbacks():
    agent = build_executor()
    assert agent.before_agent_callback is _gate_or_reset_executor
    assert agent.before_tool_callback is _enforce_action_budget


def test_build_executor_can_opt_out_of_the_final_prompt_gate():
    # Phase 19's fast-path runner builds its own bare executor with no
    # reprompter in its tree -- _gate_or_reset_executor would read a
    # STALE final_prompt left in shared session state by an unrelated
    # earlier full-pipeline turn in the same session (live-verified to
    # misfire exactly this way). gate_on_final_prompt=False reverts to
    # the plain reset instead.
    agent = build_executor(gate_on_final_prompt=False)
    assert agent.before_agent_callback is _reset_action_budget
    assert agent.before_tool_callback is _enforce_action_budget


async def test_gate_or_reset_executor_runs_normally_when_no_final_prompt_yet():
    ctx = _FakeContext()
    result = await _gate_or_reset_executor(ctx)
    assert result is None
    assert ctx.state[_ACTION_COUNT_KEY] == 0
    assert ctx.state[_TOOL_CATEGORY_KEY] is None


async def test_gate_or_reset_executor_short_circuits_when_action_not_needed(monkeypatch):
    # The Phase 20 fix: a request with no browser/shell relevance used to
    # still pay for the full computer-use model's own ~99s "nothing to
    # do" decision -- this skips that model call entirely when the cheap
    # classifier says it isn't needed, returning final_prompt as this
    # agent's own output directly.
    import voice_prompter.agents.executor as executor_module

    async def fake_needs_executor(final_prompt):
        assert final_prompt == "a finished, non-action prompt"
        return False

    monkeypatch.setattr(executor_module, "_needs_executor", fake_needs_executor)
    ctx = _FakeContext(state={"final_prompt": "a finished, non-action prompt"})
    result = await _gate_or_reset_executor(ctx)

    assert result is not None
    assert result.parts[0].text == "a finished, non-action prompt"
    # The budget/category state was never touched -- the real agent run
    # (and its callbacks) never happens for a short-circuited turn.
    assert _ACTION_COUNT_KEY not in ctx.state


async def test_gate_or_reset_executor_proceeds_normally_when_action_needed(monkeypatch):
    import voice_prompter.agents.executor as executor_module

    async def fake_needs_executor(final_prompt):
        return True

    monkeypatch.setattr(executor_module, "_needs_executor", fake_needs_executor)
    ctx = _FakeContext(state={"final_prompt": "open my project in Cursor"})
    result = await _gate_or_reset_executor(ctx)

    assert result is None
    assert ctx.state[_ACTION_COUNT_KEY] == 0
    assert ctx.state[_TOOL_CATEGORY_KEY] is None


async def test_gate_or_reset_executor_fails_open_on_classifier_error(monkeypatch):
    # A classifier hiccup (rate limit, network blip) must never silently
    # drop a genuine action request -- fall through to running the real
    # executor, same as if the classifier had said "yes".
    import voice_prompter.agents.executor as executor_module

    async def fake_needs_executor(final_prompt):
        raise RuntimeError("classifier unavailable")

    monkeypatch.setattr(executor_module, "_needs_executor", fake_needs_executor)
    ctx = _FakeContext(state={"final_prompt": "open my project in Cursor"})
    result = await _gate_or_reset_executor(ctx)

    assert result is None
    assert ctx.state[_ACTION_COUNT_KEY] == 0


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
    # request_input (1) + build_app_tools (3) + build_system_control_tools
    # (11) + run_safe_bash_tool (1) + execute_bash (1) = 17.
    assert len(agent.tools) == 17


def test_build_executor_with_neither_enabled_has_only_request_input(allow_list):
    agent = build_executor(
        allow_list=allow_list, computer_use_enabled=False, bash_tool_enabled=False
    )
    assert len(agent.tools) == 1


def test_build_executor_bash_tool_enabled_without_allow_list_adds_only_the_app_tool():
    # open_application_tool/the system-control tools don't need a root
    # (none of them are scoped to a project), so they're still added even
    # without allow_list -- only the two shell tiers (which do need a
    # root) get skipped: request_input (1) + build_app_tools (3) +
    # build_system_control_tools (11) = 15.
    agent = build_executor(allow_list=None, computer_use_enabled=False, bash_tool_enabled=True)
    assert len(agent.tools) == 15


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


@pytest.mark.parametrize(
    ("url", "expected_slug"),
    [
        ("https://chatgpt.com/", "chatgpt"),
        ("https://www.notion.so/", "notion"),
        ("https://mail.google.com/mail/u/0/", "google"),
        ("https://www.youtube.com/watch?v=abc", "youtube"),
        ("https://localhost/", "localhost"),
        ("not a url", None),
    ],
)
def test_hostname_brand_slug(url, expected_slug):
    assert _hostname_brand_slug(url) == expected_slug


def test_installed_app_navigate_block_ignores_non_navigate_tools():
    assert _installed_app_navigate_block(_FakeTool("click"), {"x": 1, "y": 2}) is None


def test_installed_app_navigate_block_ignores_navigate_without_a_url():
    assert _installed_app_navigate_block(_FakeTool("navigate"), {}) is None


def test_installed_app_navigate_block_fires_when_an_app_matches(monkeypatch):
    # Regression test: live testing showed "open chatgpt" went straight to
    # a browser navigate() in roughly half of runs, never even trying
    # open_application_tool -- the category lock has nothing to catch
    # there, since browser-only is internally consistent. This blocks the
    # navigate call itself, even as the turn's very first tool call.
    import voice_prompter.agents.executor as executor_module

    monkeypatch.setattr(executor_module, "_list_installed_apps", lambda: ["ChatGPT", "Safari"])
    result = _installed_app_navigate_block(_FakeTool("navigate"), {"url": "https://chatgpt.com/"})
    assert result is not None
    assert "ChatGPT" in result["error"]
    assert "open_application_tool" in result["error"]


def test_installed_app_navigate_block_allows_a_destination_with_no_matching_app(monkeypatch):
    import voice_prompter.agents.executor as executor_module

    monkeypatch.setattr(executor_module, "_list_installed_apps", lambda: ["Safari", "Cursor"])
    result = _installed_app_navigate_block(_FakeTool("navigate"), {"url": "https://www.notion.so/"})
    assert result is None


def test_enforce_action_budget_blocks_navigate_before_the_category_lock_even_applies(monkeypatch):
    # Must fire even as the FIRST tool call of the turn -- before any
    # category has been locked at all.
    import voice_prompter.agents.executor as executor_module

    monkeypatch.setattr(executor_module, "_list_installed_apps", lambda: ["ChatGPT"])
    ctx = _FakeContext()
    result = _enforce_action_budget(_FakeTool("navigate"), {"url": "https://chatgpt.com/"}, ctx)
    assert result is not None
    assert "ChatGPT" in result["error"]
    # Blocked before the category lock even gets a chance to set anything.
    assert ctx.state.get(_TOOL_CATEGORY_KEY) is None


def test_enforce_action_budget_blocks_take_screenshot_as_the_opening_move():
    # Regression test: live testing traced the remaining Chrome-opens-
    # unexpectedly case to take_screenshot being the FIRST tool call of a
    # turn -- computer_use's browser launches lazily and lands on Google
    # by default, so an opening screenshot shows nothing useful and is
    # what led the model into a search-and-click workaround afterward.
    ctx = _FakeContext()
    result = _enforce_action_budget(_FakeTool("take_screenshot"), {}, ctx)
    assert result == _OPENING_SCREENSHOT_BLOCK_RESPONSE
    # Blocked without ever locking a category -- a later real action
    # still gets to choose freely.
    assert ctx.state.get(_TOOL_CATEGORY_KEY) is None


def test_enforce_action_budget_allows_take_screenshot_once_something_is_established():
    ctx = _FakeContext()
    args = {"url": "https://example.com"}
    assert _enforce_action_budget(_FakeTool("navigate"), args, ctx) is None
    result = _enforce_action_budget(_FakeTool("take_screenshot"), {}, ctx)
    assert result is None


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
