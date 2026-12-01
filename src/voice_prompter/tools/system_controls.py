"""macOS system controls for Phase 19's daily-task fast path (roadmap_
jarvis_ui.md, "Action layer") -- battery status, volume, Wi-Fi, display
sleep/lock, a whole-screen screenshot, and clipboard read/write. Most are
read-only or trivially reversible; set_wifi_power(False), sleep_display,
and lock_screen are the exceptions (see their own docstrings) and need
the same confirm-tier instruction mechanism quit_app (tools/apps.py)
uses -- enforced in executor.py's instruction, not here.

sleep_display and lock_screen were implemented from documented macOS
mechanisms (`pmset displaysleepnow`, CGSession -suspend) but deliberately
NOT live-tested: either would have disrupted the very session being used
to verify it. Covered by unit tests only -- the live round-trip is
unverified.

Do NOT need an AllowList: none of these are scoped to a project root the
way file tools are -- they act on the machine itself, not a project.

Bluetooth and Do Not Disturb/Focus toggling are deliberately NOT included
here (see roadmap_jarvis_ui.md Phase 19): Bluetooth has no built-in macOS
CLI (would need a third-party dependency like `blueutil`, not something
to add silently), and this macOS version (15.6) has no stable public CLI
for Focus modes either -- both stay open/blocked, not quietly skipped.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable

from voice_prompter.delivery import DeliveryError, copy_to_clipboard

_OSASCRIPT_TIMEOUT_SECONDS = 10

_BATTERY_PERCENT_RE = re.compile(r"(\d+)%")
_BATTERY_STATUS_RE = re.compile(r"%;\s*([^;]+);")


def _run_osascript(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["osascript", "-e", script],
        capture_output=True,
        text=True,
        timeout=_OSASCRIPT_TIMEOUT_SECONDS,
    )


def build_system_control_tools() -> list[Callable]:
    """Factory, matching every other tools/*.py module's convention."""

    def get_battery_status() -> dict:
        """Battery percentage, charging status, and current power source
        (e.g. "AC Power" or "Battery Power")."""
        try:
            result = subprocess.run(
                ["pmset", "-g", "batt"],
                capture_output=True,
                text=True,
                timeout=_OSASCRIPT_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return {"error": "Reading battery status timed out."}
        output = result.stdout
        # Real output looks like:
        #   Now drawing from 'AC Power'
        #    -InternalBattery-0 (id=...)	100%; finishing charge; 0:00 remaining present: true
        power_source_match = re.search(r"drawing from '([^']+)'", output)
        percent_match = _BATTERY_PERCENT_RE.search(output)
        status_match = _BATTERY_STATUS_RE.search(output)
        if percent_match is None:
            return {
                "error": "Could not find a battery in pmset's output -- this may be a desktop Mac."
            }
        return {
            "percentage": int(percent_match.group(1)),
            "charging_status": status_match.group(1).strip() if status_match else None,
            "power_source": power_source_match.group(1) if power_source_match else None,
        }

    def get_volume() -> dict:
        """Current output volume (0-100) and whether it's muted."""
        volume_result = _run_osascript("output volume of (get volume settings)")
        muted_result = _run_osascript("output muted of (get volume settings)")
        if volume_result.returncode != 0 or muted_result.returncode != 0:
            return {"error": "Could not read the current volume settings."}
        return {
            "volume": int(volume_result.stdout.strip()),
            "muted": muted_result.stdout.strip() == "true",
        }

    def set_volume(level: int) -> dict:
        """Sets the output volume. Clamped to 0-100 -- an out-of-range
        value is adjusted rather than rejected, since "turn it all the
        way up" should just mean 100, not an error.

        Args:
            level: Target volume, 0 (silent) to 100 (max).
        """
        clamped = max(0, min(100, level))
        result = _run_osascript(f"set volume output volume {clamped}")
        if result.returncode != 0:
            return {"error": result.stderr.strip() or "Failed to set volume."}
        return {"volume": clamped}

    def set_mute(muted: bool) -> dict:
        """Mutes or unmutes system audio output, independent of the
        volume level (muting doesn't change what set_volume would later
        restore)."""
        value = "true" if muted else "false"
        result = _run_osascript(f"set volume output muted {value}")
        if result.returncode != 0:
            return {"error": result.stderr.strip() or "Failed to change mute state."}
        return {"muted": muted}

    def get_wifi_status() -> dict:
        """Whether Wi-Fi is powered on, and the name of the network
        currently connected to (if any)."""
        try:
            power_result = subprocess.run(
                ["networksetup", "-getairportpower", "en0"],
                capture_output=True,
                text=True,
                timeout=_OSASCRIPT_TIMEOUT_SECONDS,
            )
            network_result = subprocess.run(
                ["networksetup", "-getairportnetwork", "en0"],
                capture_output=True,
                text=True,
                timeout=_OSASCRIPT_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return {"error": "Reading Wi-Fi status timed out."}
        power_on = power_result.stdout.strip().endswith("On")
        network_line = network_result.stdout.strip()
        network_name = None
        if network_line.startswith("Current Wi-Fi Network: "):
            network_name = network_line.removeprefix("Current Wi-Fi Network: ")
        return {"power": "on" if power_on else "off", "network": network_name}

    def set_wifi_power(on: bool) -> dict:
        """Turns Wi-Fi on or off. CONSEQUENTIAL when turning it OFF: this
        backend's own model calls need network access, so switching Wi-Fi
        off mid-task can cut the connection this very request depends on.
        Always confirm with the user (request_input) before turning Wi-Fi
        off -- turning it back on is comparatively safe.

        Args:
            on: True to turn Wi-Fi on, False to turn it off.
        """
        value = "on" if on else "off"
        try:
            result = subprocess.run(
                ["networksetup", "-setairportpower", "en0", value],
                capture_output=True,
                text=True,
                timeout=_OSASCRIPT_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return {"error": "Changing Wi-Fi power timed out."}
        if result.returncode != 0:
            return {"error": result.stderr.strip() or "Failed to change Wi-Fi power."}
        return {"power": value}

    def sleep_display() -> dict:
        """Puts the display to sleep (not the whole Mac) via `pmset
        displaysleepnow`. CONSEQUENTIAL: the user loses visual feedback
        immediately -- always confirm with the user (request_input)
        first. NOT live-tested against a real display during development
        (would have blanked the very screen being used to verify it) --
        implemented from the documented `pmset` command and covered by
        unit tests only; the live round-trip is unverified."""
        try:
            result = subprocess.run(
                ["pmset", "displaysleepnow"],
                capture_output=True,
                text=True,
                timeout=_OSASCRIPT_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return {"error": "Sleeping the display timed out."}
        if result.returncode != 0:
            return {"error": result.stderr.strip() or "Failed to sleep the display."}
        return {"slept": True}

    def lock_screen() -> dict:
        """Locks the screen immediately, requiring the user's password
        (or biometric) to get back in. CONSEQUENTIAL and harder to walk
        back than sleep_display -- always confirm with the user
        (request_input) first. NOT live-tested (would have locked the
        very session being used to verify it, including whatever this
        backend's own mic capture needs -- the exact risk
        roadmap_jarvis_ui.md flagged as unverified); implemented from
        the documented CGSession mechanism and covered by unit tests
        only."""
        cgsession = (
            "/System/Library/CoreServices/Menu Extras/User.menu/Contents/Resources/CGSession"
        )
        try:
            result = subprocess.run(
                [cgsession, "-suspend"],
                capture_output=True,
                text=True,
                timeout=_OSASCRIPT_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return {"error": "Locking the screen timed out."}
        if result.returncode != 0:
            return {"error": result.stderr.strip() or "Failed to lock the screen."}
        return {"locked": True}

    def take_desktop_screenshot(save_path: str | None = None) -> dict:
        """Captures the whole screen to a PNG file -- distinct from
        computer_use's own `take_screenshot` action, which only captures
        a specific browser tab, not the full desktop. Named differently
        on purpose: both tools are registered on the same agent, and
        ADK's toolset would collide on a shared name.

        Args:
            save_path: Where to save the PNG. Defaults to a timestamped
                file in the user's Desktop folder if omitted.
        """
        from datetime import datetime
        from pathlib import Path

        path = (
            Path(save_path).expanduser()
            if save_path
            else Path.home() / "Desktop" / f"screenshot-{datetime.now():%Y%m%d-%H%M%S}.png"
        )
        try:
            result = subprocess.run(
                ["screencapture", "-x", str(path)],
                capture_output=True,
                text=True,
                timeout=_OSASCRIPT_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return {"error": "Taking the screenshot timed out."}
        if result.returncode != 0:
            return {"error": result.stderr.strip() or "Failed to take screenshot."}
        return {"saved_to": str(path)}

    def copy_text_to_clipboard(text: str) -> dict:
        """Copies text to the system clipboard."""
        try:
            copy_to_clipboard(text)
        except DeliveryError as exc:
            return {"error": str(exc)}
        return {"copied": True}

    def read_clipboard_text() -> dict:
        """Reads the current text content of the system clipboard."""
        try:
            result = subprocess.run(
                ["pbpaste"],
                capture_output=True,
                text=True,
                timeout=_OSASCRIPT_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return {"error": "Reading the clipboard timed out."}
        if result.returncode != 0:
            return {"error": result.stderr.strip() or "Failed to read clipboard."}
        return {"text": result.stdout}

    return [
        get_battery_status,
        get_volume,
        set_volume,
        set_mute,
        get_wifi_status,
        set_wifi_power,
        sleep_display,
        lock_screen,
        take_desktop_screenshot,
        copy_text_to_clipboard,
        read_clipboard_text,
    ]
