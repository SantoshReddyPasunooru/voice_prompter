import pytest

from voice_prompter.fast_path import is_fast_path_request


@pytest.mark.parametrize(
    "text",
    [
        "open Spotify",
        "Open Chrome",
        "  open   chatgpt  ",
        "launch Cursor",
        "start TextEdit",
        "Open my project in Cursor",
    ],
)
def test_matches_simple_open_requests(text):
    assert is_fast_path_request(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "fix the login bug in my auth service",
        "write a haiku about autumn leaves",
        "what's the difference between TCP and UDP",
        "",
        "   ",
    ],
)
def test_does_not_match_non_open_requests(text):
    assert is_fast_path_request(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "open my project in Cursor and then run the tests",
        "open the file and tell me what function is broken",
        "launch Chrome, then search for the weather",
        "start the server before I open the docs",
    ],
)
def test_does_not_match_multi_step_requests(text):
    # A real multi-step task needs the full pipeline (or at minimum more
    # judgment than a zero-cost heuristic should attempt) -- a false
    # positive here would misroute a real prompt-crafting request into
    # the narrow executor-only path, which skips project context and
    # clarification entirely.
    assert is_fast_path_request(text) is False


def test_does_not_match_an_overly_long_request():
    long_request = "open " + " ".join(f"word{i}" for i in range(20))
    assert is_fast_path_request(long_request) is False


def test_open_must_be_a_whole_word_prefix():
    # "opening" shouldn't match just because it starts with "open" --
    # the prefix check requires "open " (with the trailing space).
    assert is_fast_path_request("opening a new chapter in my life") is False
