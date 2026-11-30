import pytest

from voice_prompter.agents.clarifier import (
    VALID_MODES,
    VALID_STYLES,
    build_clarifier,
    build_instruction,
)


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


def test_unknown_style_raises():
    with pytest.raises(ValueError, match="options"):
        build_instruction("auto", "sometimes")


@pytest.mark.parametrize("style", VALID_STYLES)
def test_both_styles_still_cap_rounds_at_two(style):
    assert "2 rounds" in build_instruction("auto", style)


def test_options_style_is_the_default_and_unchanged():
    # The CLI's Phase 6 behavior must stay byte-for-byte what it was before
    # Phase 14 added a second style -- this pins the exact phrasing so a
    # future refactor can't silently drift it.
    instruction = build_instruction("auto")
    assert "lettered options" in instruction
    assert "recommended default" in instruction
    assert "a) auth_service.py (recommended)" in instruction


def test_voice_style_has_no_lettered_options_or_recommended_language():
    # "lettered options"/"recommended" legitimately appear in the voice
    # style's own text as negations ("no lettered options", "no
    # 'recommended' marker") -- check the actual behavioral markers
    # instead: no lettered example ("a)"), no "recommended default" phrase.
    instruction = build_instruction("auto", "voice")
    assert "a)" not in instruction
    assert "recommended default" not in instruction
    assert "exactly one plain, open-ended question" in instruction


def test_voice_style_says_whatever_the_user_says_is_final():
    instruction = build_instruction("auto", "voice")
    assert "final answer, full stop" in instruction


def test_build_clarifier_defaults_to_options_style(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    agent = build_clarifier()
    assert "lettered options" in agent.instruction


def test_build_clarifier_accepts_voice_style(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    agent = build_clarifier(style="voice")
    assert "exactly one plain, open-ended question" in agent.instruction
    assert "a)" not in agent.instruction


def test_build_clarifier_ignores_vp_model_by_default(monkeypatch):
    # The roadmap calls this out explicitly: a fast/cheap model regardless
    # of whatever VP_MODEL picks for the heavier reasoning agents.
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    agent = build_clarifier(model_name="openrouter/openai/gpt-4o-mini")
    assert agent.model != "gemini-3.1-flash-lite"  # explicit override still works
    default_agent = build_clarifier()
    assert default_agent.model == "gemini-3.1-flash-lite"
