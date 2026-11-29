import pytest

from voice_prompter.agents.reprompter import (
    DEFAULT_MODE,
    VALID_MODES,
    build_instruction,
    build_reprompter,
)

_REQUIRED_SECTIONS = [
    "Role",
    "Goal",
    "Context",
    "Constraints",
    "Assumptions",
    "Open Questions",
    "Expected Output",
]


def test_default_mode_is_detailed():
    assert DEFAULT_MODE == "detailed"
    assert DEFAULT_MODE in VALID_MODES


@pytest.mark.parametrize("mode", VALID_MODES)
def test_instruction_contains_required_sections(mode):
    instruction = build_instruction(mode)
    for section in _REQUIRED_SECTIONS:
        assert section in instruction


@pytest.mark.parametrize("mode", VALID_MODES)
def test_instruction_names_its_own_mode(mode):
    instruction = build_instruction(mode)
    assert f"Mode: {mode}" in instruction


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="detailed"):
        build_instruction("not-a-real-mode")


def test_instruction_forbids_inventing_requirements():
    instruction = build_instruction()
    assert "Never invent requirements" in instruction
    assert "Assumptions" in instruction


def test_instruction_references_context_bundle_state_optionally():
    # "?" makes this an optional ADK state placeholder — it must resolve to
    # an empty string (not raise) when context_gatherer hasn't run, e.g.
    # when the reprompter is used standalone.
    instruction = build_instruction()
    assert "{context_bundle?}" in instruction


def test_instruction_handles_speech_artifacts():
    instruction = build_instruction()
    assert "filler words" in instruction
    assert "disfluencies" in instruction


def test_build_reprompter_sets_output_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    agent = build_reprompter("gemini-3.1-flash-lite")
    assert agent.output_key == "final_prompt"
    assert agent.name == "reprompter"


def test_build_reprompter_propagates_unknown_mode(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    with pytest.raises(ValueError):
        build_reprompter("gemini-3.1-flash-lite", mode="not-a-real-mode")
