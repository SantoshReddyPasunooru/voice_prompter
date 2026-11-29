"""File and project-structure context tools for the context_gatherer agent.

Every function here takes an AllowList explicitly, but the model-facing
tools built by build_context_tools() close over it so the model never sees
or controls it — it can only ask about paths inside whatever was configured.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

from voice_prompter.tools.safety import (
    IGNORED_DIR_NAMES,
    MAX_FILE_BYTES,
    AllowList,
    SafetyError,
    is_blocked_dir_name,
    is_blocked_filename,
    is_probably_binary,
    load_gitignore_spec,
    redact_secrets,
)

_MANIFEST_NAMES = (
    "pyproject.toml",
    "package.json",
    "Cargo.toml",
    "go.mod",
    "pom.xml",
    "build.gradle",
    "Gemfile",
    "composer.json",
    "requirements.txt",
)
_README_NAMES = ("README.md", "README.rst", "README.txt")


def get_project_tree(root: str, allow_list: AllowList, max_depth: int = 3) -> str:
    """Compact ASCII tree of `root`, skipping ignored/gitignored/secret entries."""
    root_path = allow_list.check(Path(root))
    gitignore_spec = load_gitignore_spec(root_path)
    lines = [f"{root_path.name}/"]

    def is_ignored(path: Path) -> bool:
        rel = path.relative_to(root_path)
        return bool(gitignore_spec and gitignore_spec.match_file(str(rel)))

    def walk(dir_path: Path, depth: int, prefix: str) -> None:
        if depth > max_depth:
            return
        try:
            entries = sorted(dir_path.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        except PermissionError:
            return
        for entry in entries:
            if entry.is_dir():
                if entry.name in IGNORED_DIR_NAMES or is_blocked_dir_name(entry.name):
                    continue
                if is_ignored(entry):
                    continue
                lines.append(f"{prefix}{entry.name}/")
                walk(entry, depth + 1, prefix + "  ")
            else:
                if is_blocked_filename(entry.name) or is_ignored(entry):
                    continue
                lines.append(f"{prefix}{entry.name}")

    walk(root_path, 1, "  ")
    return "\n".join(lines)


def read_file(path: str, allow_list: AllowList, max_lines: int = 200) -> str:
    """Bounded, safety-checked read of a single text file."""
    resolved = allow_list.check(Path(path))
    if is_blocked_filename(resolved.name):
        raise SafetyError(f"{path} is a blocked secret file.")
    if not resolved.is_file():
        raise SafetyError(f"{path} is not a file.")
    if resolved.stat().st_size > MAX_FILE_BYTES:
        raise SafetyError(f"{path} is larger than {MAX_FILE_BYTES} bytes.")
    if is_probably_binary(resolved):
        raise SafetyError(f"{path} looks like a binary file.")

    lines = []
    with resolved.open(errors="ignore") as f:
        for i, line in enumerate(f):
            if i >= max_lines:
                lines.append(f"... (truncated after {max_lines} lines)")
                break
            lines.append(line.rstrip("\n"))
    return redact_secrets("\n".join(lines))


def project_summary(root: str, allow_list: AllowList) -> str:
    """Languages/frameworks signal: which manifest files exist, plus the
    first lines of README, if present."""
    root_path = allow_list.check(Path(root))
    found = [name for name in _MANIFEST_NAMES if (root_path / name).is_file()]
    parts = [f"Manifests found: {', '.join(found) if found else 'none'}"]

    readme_name = next((n for n in _README_NAMES if (root_path / n).is_file()), None)
    if readme_name:
        text = read_file(str(root_path / readme_name), allow_list, max_lines=20)
        parts.append(f"{readme_name} (first 20 lines):\n{text}")
    return "\n\n".join(parts)


def _iter_files(root_path: Path, gitignore_spec):
    for dirpath, dirnames, filenames in os.walk(root_path):
        dirnames[:] = [
            d for d in dirnames if d not in IGNORED_DIR_NAMES and not is_blocked_dir_name(d)
        ]
        for filename in filenames:
            if is_blocked_filename(filename):
                continue
            full = Path(dirpath) / filename
            rel = full.relative_to(root_path)
            if gitignore_spec and gitignore_spec.match_file(str(rel)):
                continue
            yield full


def search_files(query: str, root: str, allow_list: AllowList, max_results: int = 20) -> list[dict]:
    """Filename and content search under `root` (pure Python, case-insensitive
    substring match — no ripgrep dependency). Returns up to `max_results`
    matches as {"path", "line", "snippet"}."""
    root_path = allow_list.check(Path(root))
    gitignore_spec = load_gitignore_spec(root_path)
    query_lower = query.lower()
    results: list[dict] = []

    for path in _iter_files(root_path, gitignore_spec):
        if len(results) >= max_results:
            break
        rel = str(path.relative_to(root_path))
        if query_lower in path.name.lower():
            results.append({"path": rel, "line": None, "snippet": path.name})
            continue
        try:
            if is_probably_binary(path) or path.stat().st_size > MAX_FILE_BYTES:
                continue
            with path.open(errors="ignore") as f:
                for lineno, line in enumerate(f, start=1):
                    if query_lower in line.lower():
                        results.append({"path": rel, "line": lineno, "snippet": line.strip()[:200]})
                        break
        except OSError:
            continue
    return results


def build_context_tools(allow_list: AllowList) -> list[Callable]:
    """Builds the model-facing tool functions, bound to `allow_list`."""

    def get_project_tree_tool(root: str, max_depth: int = 3) -> str:
        """Returns a compact ASCII tree of a project directory, skipping
        ignored, gitignored, and secret files/directories. Call this first to
        see where things live before reading any specific file.

        Args:
            root: Absolute path to the directory to show.
            max_depth: Maximum directory depth to descend.
        """
        return get_project_tree(root, allow_list, max_depth=max_depth)

    def project_summary_tool(root: str) -> str:
        """Returns a short summary of the project at `root`: which manifest
        files are present (pyproject.toml, package.json, etc.) and the first
        lines of its README, if any.

        Args:
            root: Absolute path to the project directory.
        """
        return project_summary(root, allow_list)

    def search_files_tool(query: str, root: str, max_results: int = 20) -> list[dict]:
        """Searches filenames and file contents under `root` for `query`
        (case-insensitive substring match). Returns up to `max_results`
        matches, each with the relative path, line number (or null for a
        filename match), and a short snippet.

        Args:
            query: Text to search for.
            root: Absolute path to search under.
            max_results: Maximum number of matches to return.
        """
        return search_files(query, root, allow_list, max_results=max_results)

    def read_file_tool(path: str, max_lines: int = 200) -> str:
        """Reads up to `max_lines` lines of the file at `path`. Refuses secret
        files, binaries, oversized files, and anything outside the allowed
        project roots, and redacts any secret-shaped values found in the
        content before returning it.

        Args:
            path: Absolute path to the file to read.
            max_lines: Maximum number of lines to read.
        """
        return read_file(path, allow_list, max_lines=max_lines)

    return [get_project_tree_tool, project_summary_tool, search_files_tool, read_file_tool]
