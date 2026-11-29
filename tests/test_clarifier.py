import pytest

from voice_prompter.agents.clarifier import VALID_MODES, build_clarifier, build_instruction


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="auto"):
        build_instruction("sometimes")


@pytest.mark.parametrize("mode", VALID_MODES)
def test_instruction_names_its_own_mode(mode):
    assert f"Mode: {mode}" in build_instruction(mode)


def test_instruction_caps_rounds_at_two():
    assert "at most 2 rounds" in build_instruction()


def test_instruction_requires_no_clarification_needed_sentinel():
    assert "No clarification needed." in build_instruction()


def test_instruction_tells_it_not_to_ask_what_context_already_answers():
    instruction = build_instruction()
    assert "already resolves" in instruction or "don't ask" in instruction.lower()


def test_build_clarifier_defaults_to_cheap_model(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    agent = build_clarifier()
    assert agent.model == "gemini-3.1-flash-lite"
    assert agent.name == "clarifier"
    assert agent.output_key == "clarifications"


def test_build_clarifier_has_request_input_tool(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    agent = build_clarifier()
    tool_names = {getattr(t, "name", getattr(t, "__name__", None)) for t in agent.tools}
    assert any("request_input" in (name or "") for name in tool_names)


def test_build_clarifier_ignores_vp_model_by_default(monkeypatch):
    # The roadmap calls this out explicitly: a fast/cheap model regardless
    # of whatever VP_MODEL picks for the heavier reasoning agents.
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    agent = build_clarifier(model_name="openrouter/openai/gpt-4o-mini")
    assert agent.model != "gemini-3.1-flash-lite"  # explicit override still works
    default_agent = build_clarifier()
    assert default_agent.model == "gemini-3.1-flash-lite"
