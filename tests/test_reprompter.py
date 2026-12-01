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


@pytest.mark.parametrize("mode", VALID_MODES)
def test_instruction_never_outputs_open_questions_section(mode):
    # The whole product premise: the target model gets no further access,
    # so a dangling "Open Questions" section would just make it ask the
    # user again -- exactly the failure this tool exists to prevent.
    instruction = build_instruction(mode)
    assert "Open Questions" not in instruction


def test_instruction_states_the_self_containment_principle():
    instruction = build_instruction()
    assert "target model will see ONLY the text you write" in instruction
    assert "no access to the user's project files, browser, notes, memory" in instruction


def test_instruction_forbids_assuming_target_model_can_browse_or_read_files():
    instruction = build_instruction()
    assert "assumes the target model can browse a URL, read a file" in instruction


def test_instruction_tells_assumptions_to_state_a_decision_not_a_question():
    instruction = build_instruction()
    assert 'Never leave something here phrased as "please clarify"' in instruction


def test_build_reprompter_sets_output_key(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    agent = build_reprompter("gemini-3.1-flash-lite")
    assert agent.output_key == "final_prompt"
    assert agent.name == "reprompter"


def test_build_reprompter_propagates_unknown_mode(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    with pytest.raises(ValueError):
        build_reprompter("gemini-3.1-flash-lite", mode="not-a-real-mode")


def test_instruction_omits_executor_addendum_by_default():
    instruction = build_instruction()
    assert "A later agent with real tools runs after you" not in instruction


def test_instruction_includes_executor_addendum_when_enabled():
    # Live-verified bug (Phase 19): without this, the reprompter has no
    # idea an executor stage with real tools runs after it, and writes a
    # prompt EXPLAINING why "what's my battery/volume" or "take a
    # screenshot" is impossible -- which the executor's own Gate 2
    # classifier then reads and agrees "no action needed," short-
    # circuiting before the real, tool-equipped executor ever runs.
    instruction = build_instruction(executor_enabled=True)
    assert "A later agent with real tools runs after you" in instruction
    assert "do NOT write a prompt explaining that the request is impossible" in instruction


def test_build_reprompter_passes_executor_enabled_through_to_the_instruction(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    agent = build_reprompter("gemini-3.1-flash-lite", executor_enabled=True)
    assert "A later agent with real tools runs after you" in agent.instruction
