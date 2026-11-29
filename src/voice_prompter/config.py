"""Settings loading, .env resolution, and model selection."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from google.adk.models.lite_llm import LiteLlm

_KNOWN_INTEGRATIONS = frozenset(
    {
        "github",
        "gitlab",
        "notion",
        "google_apps",
        "linear",
        "atlassian",
        "asana",
        "google_search",
        "google_developer_knowledge",
    }
)

_KNOWN_CONTEXT_KEYS = frozenset({"extra_roots"})

DEFAULT_MODEL = "gemini-3.1-flash-lite"


class ConfigError(Exception):
    """Raised for missing credentials or invalid configuration."""


def find_project_root(start: Path | None = None) -> Path:
    """Walks up from `start` (default: this file's directory) to the folder
    containing pyproject.toml."""
    current = (start or Path(__file__).parent).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise ConfigError("Could not locate project root (no pyproject.toml found).")


_PROJECT_ROOT = find_project_root()
load_dotenv(_PROJECT_ROOT / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    model: str
    log_level: str
    integrations: dict[str, bool] = field(default_factory=dict)
    project_root: Path = _PROJECT_ROOT
    context_roots: tuple[str, ...] = field(default_factory=tuple)


def _load_integrations(project_root: Path) -> dict[str, bool]:
    toml_path = project_root / "voice_prompter.toml"
    if not toml_path.is_file():
        return dict.fromkeys(_KNOWN_INTEGRATIONS, False)

    data = tomllib.loads(toml_path.read_text())
    raw = data.get("integrations", {})

    unknown = set(raw) - _KNOWN_INTEGRATIONS
    if unknown:
        raise ConfigError(
            f"Unknown integration key(s) in voice_prompter.toml: {', '.join(sorted(unknown))}"
        )

    integrations = dict.fromkeys(_KNOWN_INTEGRATIONS, False)
    integrations.update(raw)
    return integrations


def _load_context_roots(project_root: Path) -> tuple[str, ...]:
    """Always includes `project_root`; `[context] extra_roots` in
    voice_prompter.toml adds more (e.g. "~/projects", "~/notes")."""
    toml_path = project_root / "voice_prompter.toml"
    extra: list[str] = []
    if toml_path.is_file():
        data = tomllib.loads(toml_path.read_text())
        raw = data.get("context", {})
        unknown = set(raw) - _KNOWN_CONTEXT_KEYS
        if unknown:
            raise ConfigError(
                f"Unknown context key(s) in voice_prompter.toml: {', '.join(sorted(unknown))}"
            )
        extra = list(raw.get("extra_roots", []))
    return (str(project_root), *extra)


def load_settings(project_root: Path | None = None) -> Settings:
    root = project_root or _PROJECT_ROOT
    return Settings(
        model=os.environ.get("VP_MODEL", DEFAULT_MODEL),
        log_level=os.environ.get("VP_LOG_LEVEL", "WARNING"),
        integrations=_load_integrations(root),
        project_root=root,
        context_roots=_load_context_roots(root),
    )


def resolve_model(name: str) -> str | LiteLlm:
    """Gemini model names (no "/") pass through as-is; "provider/model" names
    are wrapped for LiteLLM (e.g. OpenRouter)."""
    if "/" in name:
        return LiteLlm(model=name)
    return name


def check_credentials(model_name: str) -> None:
    """Raises ConfigError with an actionable, secret-free message if the
    credentials required by `model_name` are missing."""
    if "/" in model_name:
        if not os.environ.get("OPENROUTER_API_KEY"):
            raise ConfigError(
                "Set OPENROUTER_API_KEY in .env to use an OpenRouter model "
                "(get one at https://openrouter.ai/keys)."
            )
        return

    if not os.environ.get("GOOGLE_API_KEY"):
        raise ConfigError(
            "Set GOOGLE_API_KEY in .env (get one at https://aistudio.google.com/apikey)."
        )
