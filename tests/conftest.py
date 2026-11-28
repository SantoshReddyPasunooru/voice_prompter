"""Shared fixtures: isolate tests from the real .env and voice_prompter.toml."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def clean_env(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch):
    """Strips credential/config env vars before each test so tests never
    depend on (or are polluted by) the developer's real .env.

    Skipped for tests marked `live`, which need the real GOOGLE_API_KEY.
    """
    if "live" in request.node.keywords:
        yield
        return

    for key in (
        "GOOGLE_API_KEY",
        "OPENROUTER_API_KEY",
        "VP_MODEL",
        "VP_LOG_LEVEL",
        "GOOGLE_GENAI_USE_VERTEXAI",
    ):
        monkeypatch.delenv(key, raising=False)
    yield


@pytest.fixture
def toml_project(tmp_path, monkeypatch):
    """Returns a factory that writes voice_prompter.toml plus a pyproject.toml
    marker into a temp dir and returns that dir as a project root."""

    (tmp_path / "pyproject.toml").write_text('[project]\nname = "tmp"\n')

    def _write(toml_body: str = ""):
        if toml_body:
            (tmp_path / "voice_prompter.toml").write_text(toml_body)
        return tmp_path

    return _write
