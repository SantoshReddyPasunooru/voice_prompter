"""Input device listing, selection (remembering the last choice), and
system-audio (loopback) detection.

macOS has no built-in way to capture speaker output as an input device —
system audio capture needs a virtual loopback driver like BlackHole.
detect_loopback_device() / LOOPBACK_SETUP_MESSAGE document and detect that.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import sounddevice as sd

STATE_PATH = Path.home() / ".voice_prompter" / "device.json"

LOOPBACK_NAME_HINTS = ("blackhole", "soundflower", "loopback")

LOOPBACK_SETUP_MESSAGE = """\
System audio capture needs a virtual loopback input device — macOS has no \
built-in way to route speaker output back in as microphone input.

Recommended: BlackHole (free, open source):
    brew install blackhole-2ch

Then select "BlackHole 2ch" as the input device. If you still want to hear \
audio normally while it's being captured, create a Multi-Output Device \
(speakers + BlackHole) in Audio MIDI Setup and set that as your system \
output.\
"""


class DeviceError(Exception):
    """Raised when no matching input device can be found."""


@dataclass(frozen=True)
class InputDevice:
    index: int
    name: str
    default_samplerate: float
    max_input_channels: int


def list_input_devices() -> list[InputDevice]:
    return [
        InputDevice(
            index=info["index"],
            name=info["name"],
            default_samplerate=info["default_samplerate"],
            max_input_channels=info["max_input_channels"],
        )
        for info in sd.query_devices()
        if info["max_input_channels"] > 0
    ]


def get_default_input_device() -> InputDevice:
    devices = list_input_devices()
    if not devices:
        raise DeviceError("No input devices found.")
    default_index = sd.default.device[0]
    for device in devices:
        if device.index == default_index:
            return device
    return devices[0]


def save_last_device(index: int, state_path: Path = STATE_PATH) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps({"index": index}))


def load_last_device(state_path: Path = STATE_PATH) -> int | None:
    if not state_path.is_file():
        return None
    try:
        return json.loads(state_path.read_text()).get("index")
    except (json.JSONDecodeError, OSError):
        return None


def resolve_device(
    requested: int | str | None = None, state_path: Path = STATE_PATH
) -> InputDevice:
    """Resolves which input device to use: explicit request (index or name
    substring) > last remembered choice > system default."""
    devices = list_input_devices()
    if not devices:
        raise DeviceError("No input devices found.")

    if requested is not None:
        if isinstance(requested, int):
            for device in devices:
                if device.index == requested:
                    return device
            raise DeviceError(f"No input device with index {requested}.")
        matches = [d for d in devices if requested.lower() in d.name.lower()]
        if not matches:
            raise DeviceError(f"No input device matching {requested!r}.")
        return matches[0]

    last_index = load_last_device(state_path)
    if last_index is not None:
        for device in devices:
            if device.index == last_index:
                return device

    return get_default_input_device()


def detect_loopback_device() -> InputDevice | None:
    for device in list_input_devices():
        if any(hint in device.name.lower() for hint in LOOPBACK_NAME_HINTS):
            return device
    return None
