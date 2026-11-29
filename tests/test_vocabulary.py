import pytest

from voice_prompter.speech.vocabulary import extract_vocabulary
from voice_prompter.tools.safety import AllowList


@pytest.fixture
def sample_project(tmp_path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "voice-prompter"\ndependencies = ["google-adk>=2.15,<3", "litellm"]\n'
    )
    src = tmp_path / "src" / "voice_prompter"
    src.mkdir(parents=True)
    (src / "agent.py").write_text("x = 1\n")
    (src / "runner.py").write_text("x = 1\n")
    node_modules = tmp_path / "node_modules"
    node_modules.mkdir()
    (node_modules / "irrelevant.js").write_text("x\n")
    return tmp_path


@pytest.fixture
def allow_list(sample_project):
    return AllowList.from_paths([str(sample_project)])


def test_extracts_package_and_dependency_names(sample_project, allow_list):
    terms = extract_vocabulary(str(sample_project), allow_list)
    assert "voice-prompter" in terms
    assert "google-adk" in terms
    assert "litellm" in terms


def test_extracts_file_and_folder_stems(sample_project, allow_list):
    terms = extract_vocabulary(str(sample_project), allow_list)
    assert "agent" in terms
    assert "runner" in terms
    assert "voice_prompter" in terms
    # "src" is a deliberately-filtered generic term, not a useful transcription hint.
    assert "src" not in terms


def test_skips_ignored_directories(sample_project, allow_list):
    terms = extract_vocabulary(str(sample_project), allow_list)
    assert "node_modules" not in terms
    assert "irrelevant" not in terms


def test_respects_max_terms(sample_project, allow_list):
    terms = extract_vocabulary(str(sample_project), allow_list, max_terms=2)
    assert len(terms) <= 2
