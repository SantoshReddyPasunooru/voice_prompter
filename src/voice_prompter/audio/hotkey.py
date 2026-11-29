"""Global push-to-talk hotkey: hold to talk, release to finish.

Uses pynput, which on macOS needs Accessibility (and on recent macOS,
Input Monitoring) permission granted to whatever process runs this —
System Settings → Privacy & Security → Accessibility / Input Monitoring.
Without that permission, the listener either silently receives no events
or pynput raises on start(); there is no way to detect or grant this
permission programmatically, so this must be verified manually.

Default hotkey is the right Command key (cmd_r) — present on every Mac
keyboard including laptops, unlike the F13-F19 keys some push-to-talk
apps default to, which don't physically exist on most Mac keyboards.
"""

from __future__ import annotations

from collections.abc import Callable

from pynput import keyboard

DEFAULT_HOTKEY_NAME = "cmd_r"


def parse_hotkey(name: str) -> keyboard.Key:
    """Resolves a hotkey name (e.g. "cmd_r", "alt_r", "f13") to a pynput Key."""
    try:
        return getattr(keyboard.Key, name)
    except AttributeError as exc:
        raise ValueError(
            f"Unknown hotkey name {name!r}. See pynput.keyboard.Key for valid names "
            "(e.g. cmd_r, alt_r, ctrl_r, shift_r, f13)."
        ) from exc


class PushToTalkListener:
    """Calls on_start() when `hotkey` is pressed and on_end() when it's
    released. Repeated presses without an intervening release (key
    auto-repeat) only fire on_start() once."""

    def __init__(
        self, hotkey: keyboard.Key, on_start: Callable[[], None], on_end: Callable[[], None]
    ) -> None:
        self._hotkey = hotkey
        self._on_start = on_start
        self._on_end = on_end
        self.pressed = False
        self._listener: keyboard.Listener | None = None

    def handle_press(self, key: keyboard.Key) -> None:
        if key == self._hotkey and not self.pressed:
            self.pressed = True
            self._on_start()

    def handle_release(self, key: keyboard.Key) -> None:
        if key == self._hotkey and self.pressed:
            self.pressed = False
            self._on_end()

    def start(self) -> None:
        self._listener = keyboard.Listener(
            on_press=self.handle_press, on_release=self.handle_release
        )
        self._listener.start()

    def stop(self) -> None:
        if self._listener is not None:
            self._listener.stop()
            self._listener = None
