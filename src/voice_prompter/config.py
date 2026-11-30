"""Settings loading, .env resolution, and model selection."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv
from google.adk.models.base_llm import BaseLlm
from google.adk.models.google_llm import Gemini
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
        # Not from the original Backlog scaffold -- added when the user asked
        # to explore ADK's computer-use integration. Unlike every other
        # integration here, this one takes real actions (clicks, form
        # submissions) in a real browser, not just reads context -- left
        # off by default even once built, not auto-enabled like the
        # read-only connectors were.
        "computer_use",
        # Same reasoning as computer_use, for shell commands instead of a
        # browser (tools/bash.py) -- off by default.
        "bash_tool",
    }
)

_KNOWN_CONTEXT_KEYS = frozenset({"extra_roots"})
_KNOWN_CLARIFICATION_KEYS = frozenset({"mode", "style"})
_KNOWN_BROWSER_KEYS = frozenset({"enabled", "deny_list"})
_KNOWN_NOTES_KEYS = frozenset({"enabled"})
_KNOWN_MEMORY_KEYS = frozenset({"enabled"})

DEFAULT_MODEL = "gemini-3.1-flash-lite"
VALID_CLARIFICATION_MODES = frozenset({"off", "auto", "always"})
DEFAULT_CLARIFICATION_MODE = "auto"
# "options" is the CLI's Phase 6 keyboard-friendly style (lettered choices,
# a marked recommended default); "voice" is Phase 14's: a single plain
# spoken question, no multiple-choice card. Orthogonal to mode (which
# decides whether to ask at all) -- this decides how, once it's asking.
VALID_CLARIFIER_STYLES = frozenset({"options", "voice"})
DEFAULT_CLARIFIER_STYLE = "options"

# Illustrative defaults for sites list_open_tabs/read_tab_text never touch
# (banking, email, password managers) — extend via [browser] deny_list in
# voice_prompter.toml; there's no way to enumerate every bank, so this is
# deliberately a starting point, not a complete list.
DEFAULT_BROWSER_DENY_LIST = (
    "mail.google.com",
    "gmail.com",
    "outlook.com",
    "outlook.live.com",
    "1password.com",
    "lastpass.com",
    "bitwarden.com",
    "chase.com",
    "bankofamerica.com",
    "wellsfargo.com",
    "paypal.com",
)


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
    clarification_mode: str = DEFAULT_CLARIFICATION_MODE
    clarifier_style: str = DEFAULT_CLARIFIER_STYLE
    browser_enabled: bool = True
    browser_deny_list: tuple[str, ...] = field(default_factory=lambda: DEFAULT_BROWSER_DENY_LIST)
    notes_enabled: bool = False
    memory_enabled: bool = True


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


def _load_context_roots(project_root: Path, scope_root: Path) -> tuple[str, ...]:
    """`scope_root` (the project being worked on — the current working
    directory by default) is always included; `[context] extra_roots` in
    voice_prompter.toml (looked up next to voice_prompter itself, via
    `project_root`) adds more (e.g. "~/projects", "~/notes")."""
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
    return (str(scope_root), *extra)


def _load_clarification_mode(project_root: Path, scope_root: Path) -> str:
    """VP_CLARIFICATION_MODE env var > "[clarification] mode" in the target
    project's own voice_prompter.toml (per-project override, checked
    first) > the same key in voice_prompter's own voice_prompter.toml
    (global default) > DEFAULT_CLARIFICATION_MODE."""
    env_value = os.environ.get("VP_CLARIFICATION_MODE")
    if env_value:
        if env_value not in VALID_CLARIFICATION_MODES:
            raise ConfigError(
                f"Invalid VP_CLARIFICATION_MODE={env_value!r}; "
                f"choose one of {sorted(VALID_CLARIFICATION_MODES)}"
            )
        return env_value

    seen_roots: list[Path] = []
    for candidate_root in (scope_root, project_root):
        if candidate_root in seen_roots:
            continue
        seen_roots.append(candidate_root)
        toml_path = candidate_root / "voice_prompter.toml"
        if not toml_path.is_file():
            continue
        data = tomllib.loads(toml_path.read_text())
        raw = data.get("clarification", {})
        if not raw:
            continue
        unknown = set(raw) - _KNOWN_CLARIFICATION_KEYS
        if unknown:
            raise ConfigError(
                f"Unknown clarification key(s) in {toml_path}: {', '.join(sorted(unknown))}"
            )
        mode = raw.get("mode")
        if mode is None:
            continue
        if mode not in VALID_CLARIFICATION_MODES:
            raise ConfigError(
                f"Invalid clarification mode {mode!r} in {toml_path}; "
                f"choose one of {sorted(VALID_CLARIFICATION_MODES)}"
            )
        return mode

    return DEFAULT_CLARIFICATION_MODE


def _load_clarifier_style(project_root: Path, scope_root: Path) -> str:
    """VP_CLARIFIER_STYLE env var > "[clarification] style" in the target
    project's own voice_prompter.toml (per-project override, checked
    first) > the same key in voice_prompter's own voice_prompter.toml
    (global default) > DEFAULT_CLARIFIER_STYLE. Same [clarification]
    section as mode, same precedence order, just a different key — the
    unknown-key check in _load_clarification_mode already covers "style"
    via _KNOWN_CLARIFICATION_KEYS, so this function doesn't repeat it."""
    env_value = os.environ.get("VP_CLARIFIER_STYLE")
    if env_value:
        if env_value not in VALID_CLARIFIER_STYLES:
            raise ConfigError(
                f"Invalid VP_CLARIFIER_STYLE={env_value!r}; "
                f"choose one of {sorted(VALID_CLARIFIER_STYLES)}"
            )
        return env_value

    seen_roots: list[Path] = []
    for candidate_root in (scope_root, project_root):
        if candidate_root in seen_roots:
            continue
        seen_roots.append(candidate_root)
        toml_path = candidate_root / "voice_prompter.toml"
        if not toml_path.is_file():
            continue
        data = tomllib.loads(toml_path.read_text())
        raw = data.get("clarification", {})
        style = raw.get("style")
        if style is None:
            continue
        if style not in VALID_CLARIFIER_STYLES:
            raise ConfigError(
                f"Invalid clarifier style {style!r} in {toml_path}; "
                f"choose one of {sorted(VALID_CLARIFIER_STYLES)}"
            )
        return style

    return DEFAULT_CLARIFIER_STYLE


def _load_toml_table(
    project_root: Path, scope_root: Path, section: str, known_keys: frozenset[str]
) -> dict:
    """Merges `[section]` from `project_root`'s voice_prompter.toml (global
    default, read first) with `scope_root`'s own (per-project override,
    read second so it wins per-key) — same two files every other Phase 7
    setting reads, just generalized instead of hand-rolling the merge
    again for each one."""
    merged: dict = {}
    for candidate_root in dict.fromkeys((project_root, scope_root)):  # dedup, keep order
        toml_path = candidate_root / "voice_prompter.toml"
        if not toml_path.is_file():
            continue
        data = tomllib.loads(toml_path.read_text())
        raw = data.get(section, {})
        if not raw:
            continue
        unknown = set(raw) - known_keys
        if unknown:
            raise ConfigError(
                f"Unknown {section} key(s) in {toml_path}: {', '.join(sorted(unknown))}"
            )
        merged.update(raw)
    return merged


def _load_browser_settings(project_root: Path, scope_root: Path) -> tuple[bool, tuple[str, ...]]:
    merged = _load_toml_table(project_root, scope_root, "browser", _KNOWN_BROWSER_KEYS)
    enabled = bool(merged.get("enabled", True))
    deny_list = (*DEFAULT_BROWSER_DENY_LIST, *merged.get("deny_list", ()))
    return enabled, deny_list


def _load_notes_enabled(project_root: Path, scope_root: Path) -> bool:
    merged = _load_toml_table(project_root, scope_root, "notes", _KNOWN_NOTES_KEYS)
    return bool(merged.get("enabled", False))


def _load_memory_enabled(project_root: Path, scope_root: Path) -> bool:
    merged = _load_toml_table(project_root, scope_root, "memory", _KNOWN_MEMORY_KEYS)
    return bool(merged.get("enabled", True))


def load_settings(project_root: Path | None = None, scope_root: Path | None = None) -> Settings:
    """`project_root` is where voice_prompter itself lives (for .env,
    voice_prompter.toml). `scope_root` is the project context_gatherer
    should read from — the current working directory by default, since
    voice_prompter is meant to be run from inside the project you're
    asking about, not from inside voice_prompter's own source tree."""
    root = project_root or _PROJECT_ROOT
    scope = scope_root or Path.cwd()
    browser_enabled, browser_deny_list = _load_browser_settings(root, scope)
    return Settings(
        model=os.environ.get("VP_MODEL", DEFAULT_MODEL),
        log_level=os.environ.get("VP_LOG_LEVEL", "WARNING"),
        integrations=_load_integrations(root),
        project_root=root,
        context_roots=_load_context_roots(root, scope),
        clarification_mode=_load_clarification_mode(root, scope),
        clarifier_style=_load_clarifier_style(root, scope),
        browser_enabled=browser_enabled,
        browser_deny_list=browser_deny_list,
        notes_enabled=_load_notes_enabled(root, scope),
        memory_enabled=_load_memory_enabled(root, scope),
    )


def resolve_model(name: str) -> str | LiteLlm:
    """Gemini model names (no "/") pass through as-is; "provider/model" names
    are wrapped for LiteLLM (e.g. OpenRouter)."""
    if "/" in name:
        return LiteLlm(model=name)
    return name


def resolve_llm(name: str) -> BaseLlm:
    """Like resolve_model, but always returns a concrete BaseLlm instance
    (never a bare string) — needed by APIs that require an actual model
    object, e.g. LlmEventSummarizer for session compaction."""
    resolved = resolve_model(name)
    if isinstance(resolved, str):
        return Gemini(model=resolved)
    return resolved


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
