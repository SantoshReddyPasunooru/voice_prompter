"""Safety layer shared by every context tool.

Nothing in fs_tools.py (or any future context tool) touches the filesystem
without going through this module first: a path allow-list, secret-file
blocking, secret-value redaction, and ignore rules for noisy directories.
"""

from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass
from pathlib import Path

import pathspec

MAX_FILE_BYTES = 1_000_000  # 1 MB


class SafetyError(Exception):
    """Raised when a path is outside the allow-list or touches a blocked secret."""


# Filenames/globs that are never read, regardless of allow-list.
_SECRET_NAME_GLOBS = (
    "*.pem",
    "*.key",
    "id_rsa*",
    "id_ed25519*",
    "id_dsa*",
    "id_ecdsa*",
    "credentials.json",
    "*.keychain",
    "*.keychain-db",
    "*.p12",
    "*.pfx",
)

# Directory names that are never read into, even if inside an allowed root.
_BLOCKED_DIR_NAMES = frozenset({".ssh", ".aws", ".gnupg"})

# Directory names always skipped when walking a tree (build output, caches,
# dependency trees — noisy, large, and never what the user meant).
IGNORED_DIR_NAMES = frozenset(
    {
        "node_modules",
        ".venv",
        "venv",
        ".git",
        "__pycache__",
        ".adk",
        "dist",
        "build",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
    }
)

# Secret-shaped value patterns, redacted from any text before it reaches the
# LLM. Deliberately specific (known key formats) rather than a generic
# high-entropy heuristic, which would false-positive on ordinary code.
_SECRET_VALUE_PATTERNS = [
    r"AQ\.[A-Za-z0-9_\-]{20,}",  # Google AI Studio key
    r"AIza[0-9A-Za-z\-_]{35}",  # Google API key
    r"sk-(?:or-v1-)?[A-Za-z0-9]{20,}",  # OpenAI / OpenRouter key
    r"gh[pousr]_[A-Za-z0-9]{36,}",  # GitHub token
    r"AKIA[0-9A-Z]{16}",  # AWS access key id
    r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",  # JWT
]

_SECRET_VALUE_RE = re.compile("|".join(_SECRET_VALUE_PATTERNS))


def redact_secrets(text: str) -> str:
    """Replaces any recognizable secret-shaped substring with "[REDACTED]"."""
    return _SECRET_VALUE_RE.sub("[REDACTED]", text)


def is_blocked_filename(name: str) -> bool:
    """True if a filename alone marks it as a secret file that's never read."""
    if name == ".env" or name.startswith(".env."):
        return True
    return any(fnmatch.fnmatch(name, pattern) for pattern in _SECRET_NAME_GLOBS)


def is_blocked_dir_name(name: str) -> bool:
    return name in _BLOCKED_DIR_NAMES


def is_probably_binary(path: Path, *, sniff_bytes: int = 1024) -> bool:
    """Heuristic: a NUL byte in the first chunk means treat it as binary."""
    with path.open("rb") as f:
        chunk = f.read(sniff_bytes)
    return b"\x00" in chunk


def load_gitignore_spec(root: Path) -> pathspec.PathSpec | None:
    gitignore = root / ".gitignore"
    if not gitignore.is_file():
        return None
    lines = gitignore.read_text(errors="ignore").splitlines()
    return pathspec.PathSpec.from_lines("gitignore", lines)


@dataclass(frozen=True)
class AllowList:
    """Resolved, validated set of filesystem roots that context tools may
    read from."""

    roots: tuple[Path, ...]

    @classmethod
    def from_paths(cls, paths: list[str | Path]) -> AllowList:
        resolved = tuple(Path(p).expanduser().resolve() for p in paths)
        for root in resolved:
            if len(root.parts) <= 2:  # e.g. "/" or "/Users"
                raise SafetyError(f"Refusing to allow-list {root} — too broad.")
        return cls(roots=resolved)

    def check(self, path: Path) -> Path:
        """Resolves `path` and returns it, or raises SafetyError if it falls
        outside every allowed root."""
        resolved = Path(path).expanduser().resolve()
        for root in self.roots:
            if resolved == root or resolved.is_relative_to(root):
                for part in resolved.relative_to(root).parts:
                    if is_blocked_dir_name(part):
                        raise SafetyError(f"{path} is inside a blocked directory ({part}).")
                return resolved
        raise SafetyError(f"{path} is outside the allowed context roots.")
