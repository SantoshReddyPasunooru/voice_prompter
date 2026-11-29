"""Delivery options for the final prompt: clipboard, file, terminal
(handled by the caller simply printing), and optionally pasting into
whatever app is currently focused.
"""

from __future__ import annotations

import subprocess
from pathlib import Path


class DeliveryError(Exception):
    """Raised when a delivery method fails."""


def copy_to_clipboard(text: str) -> None:
    """macOS only: copies `text` to the system clipboard via pbcopy."""
    try:
        subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise DeliveryError(f"Could not copy to clipboard: {exc}") from exc


def save_to_file(text: str, path: str | Path) -> Path:
    resolved = Path(path).expanduser()
    resolved.write_text(text)
    return resolved


def paste_into_active_app() -> None:
    """Simulates Cmd+V in the frontmost app via System Events. The text
    must already be on the clipboard (call copy_to_clipboard first).

    Needs Accessibility permission for the process running this — the same
    requirement as Phase 4's push-to-talk hotkey."""
    script = 'tell application "System Events" to keystroke "v" using command down'
    try:
        subprocess.run(["osascript", "-e", script], check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise DeliveryError(
            "Could not paste into the active app. This needs Accessibility "
            "permission for your terminal app in System Settings → Privacy "
            f"& Security → Accessibility. ({exc})"
        ) from exc
