import pytest

from voice_prompter.agents.pipeline import PIPELINE_NAME, build_pipeline, get_sub_agent
from voice_prompter.tools.safety import AllowList


@pytest.fixture
def allow_list(tmp_path):
    return AllowList.from_paths([str(tmp_path)])


@pytest.fixture(autouse=True)
def _fake_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")


def test_build_pipeline_has_two_sub_agents_in_order(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list)
    assert pipeline.name == PIPELINE_NAME
    assert [a.name for a in pipeline.sub_agents] == ["context_gatherer", "reprompter"]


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


def test_get_sub_agent_unknown_name_raises(allow_list):
    pipeline = build_pipeline("gemini-3.1-flash-lite", allow_list)
    with pytest.raises(ValueError, match="nonexistent"):
        get_sub_agent(pipeline, "nonexistent")
