import pytest


@pytest.fixture(autouse=True)
def _fake_key(monkeypatch):
    # agent.py resolves settings at import time; give it a harmless fake key
    # so importing the module doesn't fail credential checks later (it doesn't
    # call check_credentials itself, but keeps behavior consistent with real use).
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    yield


def test_app_name_and_root_agent():
    from voice_prompter import agent

    assert agent.app.name == "voice_prompter"
    assert agent.app.root_agent is agent.root_agent


def test_resumability_enabled():
    from voice_prompter import agent

    assert agent.app.resumability_config.is_resumable is True


def test_plugins_is_a_list():
    from voice_prompter import agent

    assert isinstance(agent.app.plugins, list)


def test_root_agent_is_the_full_pipeline_with_clarifier_by_default():
    from voice_prompter import agent

    assert [a.name for a in agent.root_agent.sub_agents] == [
        "context_gatherer",
        "clarifier",
        "reprompter",
    ]
    assert agent.context_gatherer is agent.root_agent.sub_agents[0]
    assert agent.clarifier is agent.root_agent.sub_agents[1]
    assert agent.reprompter is agent.root_agent.sub_agents[2]


def test_events_compaction_config_is_set():
    from voice_prompter import agent

    config = agent.app.events_compaction_config
    assert config is not None
    assert config.token_threshold == 8000
    assert config.event_retention_size == 6
    assert config.summarizer is not None
