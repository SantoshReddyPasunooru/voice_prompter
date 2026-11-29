"""Extracts project-specific terms (package names, frameworks, identifiers,
folder names) to bias Gemini Live transcription (Phase 3) toward correct
spellings of things like "pytest" or "FastAPI".
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

from voice_prompter.tools.safety import (
    IGNORED_DIR_NAMES,
    AllowList,
    is_blocked_dir_name,
    is_blocked_filename,
)

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_\-]{2,}")
_GENERIC_TERMS = frozenset({"the", "and", "for", "with", "this", "that", "src", "test", "tests"})


def _package_name(requirement: str) -> str:
    # "google-adk>=2.15,<3" -> "google-adk"
    return re.split(r"[<>=\[\s]", requirement, maxsplit=1)[0]


def _terms_from_pyproject(root: Path) -> set[str]:
    path = root / "pyproject.toml"
    if not path.is_file():
        return set()
    try:
        data = tomllib.loads(path.read_text())
    except (tomllib.TOMLDecodeError, OSError):
        return set()

    terms: set[str] = set()
    project = data.get("project", {})
    if name := project.get("name"):
        terms.add(name)
    for dep in project.get("dependencies", []):
        terms.add(_package_name(dep))
    for group in data.get("dependency-groups", {}).values():
        for dep in group:
            terms.add(_package_name(dep))
    return terms


def _terms_from_package_json(root: Path) -> set[str]:
    path = root / "package.json"
    if not path.is_file():
        return set()
    try:
        data = json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return set()

    terms: set[str] = set()
    if name := data.get("name"):
        terms.add(name)
    for section in ("dependencies", "devDependencies"):
        terms.update(data.get(section, {}).keys())
    return terms


def _terms_from_tree(root: Path, max_depth: int = 3) -> set[str]:
    terms: set[str] = set()

    def walk(dir_path: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            entries = list(dir_path.iterdir())
        except PermissionError:
            return
        for entry in entries:
            if entry.is_dir():
                if (
                    entry.name in IGNORED_DIR_NAMES
                    or is_blocked_dir_name(entry.name)
                    or entry.name.startswith(".")
                ):
                    continue
                terms.add(entry.name)
                walk(entry, depth + 1)
            elif not is_blocked_filename(entry.name):
                terms.add(entry.stem)

    walk(root, 1)
    return terms


def extract_vocabulary(root: str, allow_list: AllowList, max_terms: int = 100) -> list[str]:
    """Returns up to `max_terms` project-specific terms, longest/most
    specific first, for use as Gemini Live `custom_vocabulary` in Phase 3."""
    root_path = allow_list.check(Path(root))

    terms: set[str] = set()
    terms |= _terms_from_pyproject(root_path)
    terms |= _terms_from_package_json(root_path)
    terms |= _terms_from_tree(root_path)

    cleaned = {t for t in terms if _WORD_RE.fullmatch(t) and t.lower() not in _GENERIC_TERMS}
    return sorted(cleaned, key=lambda t: (-len(t), t.lower()))[:max_terms]
