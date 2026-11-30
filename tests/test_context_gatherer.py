import pytest

from voice_prompter.agents.context_gatherer import build_context_gatherer, build_instruction
from voice_prompter.tools.safety import AllowList

_INSTRUCTION = build_instruction(
    browser_enabled=False, notes_enabled=False, github_enabled=False, google_search_enabled=False
)


@pytest.fixture
def allow_list(tmp_path):
    return AllowList.from_paths([str(tmp_path)])


def test_build_context_gatherer_sets_output_key(allow_list, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    agent = build_context_gatherer("gemini-3.1-flash-lite", allow_list)
    assert agent.output_key == "context_bundle"
    assert agent.name == "context_gatherer"


def test_build_context_gatherer_has_four_default_tools(allow_list, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    agent = build_context_gatherer("gemini-3.1-flash-lite", allow_list)
    assert len(agent.tools) == 4


def test_build_context_gatherer_accepts_extra_toolsets(allow_list, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")

    def extra_tool() -> str:
        """A stand-in for a real toolset, e.g. the filesystem MCP toolset."""
        return "unused"

    agent = build_context_gatherer("gemini-3.1-flash-lite", allow_list, extra_toolsets=[extra_tool])
    assert extra_tool in agent.tools
    assert len(agent.tools) == 5


def test_instruction_describes_output_sections():
    assert "Relevant Files" in _INSTRUCTION
    assert "Ambiguities" in _INSTRUCTION


def test_instruction_forbids_guessing_secret_contents():
    assert "secret" in _INSTRUCTION.lower()


def test_instruction_sets_a_tool_call_budget():
    assert "6 tool calls" in _INSTRUCTION


def test_instruction_requires_listing_plausible_candidates_as_ambiguity():
    assert "ambiguity" in _INSTRUCTION.lower()


def test_github_disabled_omits_github_addendum():
    assert "list_github_issues_and_prs_tool" not in _INSTRUCTION


def test_github_enabled_adds_github_addendum():
    instruction = build_instruction(
        browser_enabled=False, notes_enabled=False, github_enabled=True, google_search_enabled=False
    )
    assert "list_github_issues_and_prs_tool" in instruction


def test_google_search_disabled_omits_google_search_addendum():
    assert "google_search" not in _INSTRUCTION


def test_google_search_enabled_adds_google_search_addendum():
    instruction = build_instruction(
        browser_enabled=False, notes_enabled=False, github_enabled=False, google_search_enabled=True
    )
    assert "google_search" in instruction
