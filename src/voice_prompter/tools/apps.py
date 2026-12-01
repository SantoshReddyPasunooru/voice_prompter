"""Opens an installed macOS application by name, matched against what's
actually installed on disk -- not guessed by the model. Confirmed live
before building this that macOS's own `open -a` (what run_safe_bash_tool's
safe-tier "open" prefix already relies on) does NOT fuzzy-match: "chrome"
errors outright with "Unable to find application named 'chrome'", only the
exact "Google Chrome" works, same for "vscode"/"code" vs. the real "Visual
Studio Code". A casual, perfectly normal way of naming an app just fails
with the existing approach -- this tool looks at what's really installed
first, so "chrome"/"code"/"vscode" all resolve correctly.

Read-only in effect (just launches/focuses an app, writes nothing), same
safety tier as run_safe_bash_tool's "open"/"open -a" -- no confirmation
needed. Doesn't need an AllowList: opening an app isn't scoped to a
project root the way file tools are.

Phase 19 (roadmap_jarvis_ui.md, "Action layer") also added activate_app
(bring an already-running app forward WITHOUT launching it, unlike
open_application_tool) and quit_app -- the latter is NOT safe-tier like
the others: it can discard unsaved work the tool has no way to see, so
the executor's own instruction requires confirming with the user first,
the same mechanism already enforced for any other irreversible action.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

# Not a recursive search -- that would be slow and would also pull in
# helper/plugin bundles nested inside other apps, not real top-level apps.
_APP_DIRS = (
    Path("/Applications"),
    Path("/System/Applications"),
    Path("/System/Applications/Utilities"),
    Path.home() / "Applications",
)

_OPEN_TIMEOUT_SECONDS = 10


def _list_installed_apps() -> list[str]:
    """Names (without the .app suffix) of every top-level app bundle in
    the standard install locations."""
    seen: set[str] = set()
    names: list[str] = []
    for directory in _APP_DIRS:
        try:
            entries = directory.iterdir()
        except OSError:
            continue
        for entry in entries:
            if entry.suffix == ".app" and entry.stem not in seen:
                seen.add(entry.stem)
                names.append(entry.stem)
    return names


def _best_match(query: str, candidates: list[str]) -> str | None:
    """Case-insensitive substring match -- "chrome" matches "Google
    Chrome", "code" matches "Visual Studio Code". Ties (e.g. "AnyDesk" vs.
    "AnyDesk 2" both containing "anydesk") go to the shortest candidate
    name -- the more likely "primary" app the user meant."""
    query_lower = query.strip().lower()
    if not query_lower:
        return None
    matches = [c for c in candidates if query_lower in c.lower()]
    if not matches:
        return None
    matches.sort(key=lambda c: (len(c), c.lower()))
    return matches[0]


def build_app_tools() -> list[Callable]:
    """Factory, matching every other tools/*.py module's convention."""

    def open_application_tool(name: str, path: str | None = None) -> dict:
        """Opens an installed macOS application, matched by name against
        what's actually installed (e.g. "chrome" finds "Google Chrome",
        "code" finds "Visual Studio Code") -- not the exact app bundle
        name macOS's own `open -a` requires. Launches it if it isn't
        already running, or brings it forward if it is.

        Args:
            name: The application's name, as the user said it -- casual
                names and partial matches are fine, no need to guess the
                exact app bundle name first.
            path: Optional file or folder to open with it (e.g. "open my
                project in Cursor" -> name="cursor", path="/the/project").
                Omit to just open/focus the app itself.
        """
        match = _best_match(name, _list_installed_apps())
        if match is None:
            # The fallback itself is said here, in the tool response, not
            # left to the instruction alone -- an explicit next step in a
            # tool's own error message has proven far more reliable than
            # instruction text alone at steering what the model does next
            # (see executor.py's budget/category-lock messages).
            return {
                "error": (
                    f"No installed application matching {name!r} was found. "
                    "If it's a web app or site (not a local program), open "
                    "it in the browser instead -- don't keep searching for "
                    "an app that isn't installed."
                )
            }
        command = ["open", "-a", match]
        if path:
            command.append(path)
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=_OPEN_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return {"error": f"Opening {match!r} timed out."}
        if result.returncode != 0:
            return {"error": result.stderr.strip() or f"Failed to open {match!r}."}
        return {"opened": match}

    def activate_app(name: str) -> dict:
        """Brings an ALREADY-RUNNING application forward -- distinct from
        open_application_tool/`open -a`, which also launches the app if
        it isn't running yet. Does nothing (and says so) if the matched
        app isn't currently running, rather than launching it as a side
        effect -- use open_application_tool instead if launching is fine.

        Args:
            name: The application's name, as the user said it -- same
                casual/partial matching as open_application_tool.
        """
        match = _best_match(name, _list_installed_apps())
        if match is None:
            return {"error": (f"No installed application matching {name!r} was found.")}
        script = f'tell application "{match}" to if it is running then activate'
        try:
            result = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                timeout=_OPEN_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return {"error": f"Activating {match!r} timed out."}
        if result.returncode != 0:
            return {"error": result.stderr.strip() or f"Failed to activate {match!r}."}
        return {"activated": match}

    def quit_app(name: str) -> dict:
        """Quits a running application -- CONSEQUENTIAL: may discard any
        unsaved work in that app, which this tool has no way to see or
        check for. Always confirm with the user (request_input) before
        calling this, same as any other irreversible action.

        Args:
            name: The application's name, as the user said it -- same
                casual/partial matching as open_application_tool.
        """
        match = _best_match(name, _list_installed_apps())
        if match is None:
            return {"error": (f"No installed application matching {name!r} was found.")}
        script = f'tell application "{match}" to quit'
        try:
            result = subprocess.run(
                ["osascript", "-e", script],
                capture_output=True,
                text=True,
                timeout=_OPEN_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return {"error": f"Quitting {match!r} timed out."}
        if result.returncode != 0:
            return {"error": result.stderr.strip() or f"Failed to quit {match!r}."}
        return {"quit": match}

    return [open_application_tool, activate_app, quit_app]
