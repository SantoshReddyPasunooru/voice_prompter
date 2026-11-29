import pytest

from voice_prompter.audio.devices import (
    DeviceError,
    InputDevice,
    detect_loopback_device,
    get_default_input_device,
    list_input_devices,
    load_last_device,
    resolve_device,
    save_last_device,
)

_FAKE_DEVICES = [
    {
        "index": 0,
        "name": "iPhone Microphone",
        "default_samplerate": 48000.0,
        "max_input_channels": 1,
    },
    {
        "index": 1,
        "name": "MacBook Air Microphone",
        "default_samplerate": 48000.0,
        "max_input_channels": 1,
    },
    {
        "index": 2,
        "name": "MacBook Air Speakers",
        "default_samplerate": 48000.0,
        "max_input_channels": 0,
    },
]

_FAKE_DEVICES_WITH_LOOPBACK = [
    *_FAKE_DEVICES,
    {"index": 3, "name": "BlackHole 2ch", "default_samplerate": 48000.0, "max_input_channels": 2},
]


@pytest.fixture
def fake_sd(monkeypatch):
    import voice_prompter.audio.devices as devices_module

    class _FakeDefault:
        device = (1, 2)

    monkeypatch.setattr(devices_module.sd, "query_devices", lambda: _FAKE_DEVICES)
    monkeypatch.setattr(devices_module.sd, "default", _FakeDefault())
    return devices_module


def test_list_input_devices_excludes_output_only(fake_sd):
    devices = list_input_devices()
    names = {d.name for d in devices}
    assert "iPhone Microphone" in names
    assert "MacBook Air Microphone" in names
    assert "MacBook Air Speakers" not in names


def test_get_default_input_device(fake_sd):
    device = get_default_input_device()
    assert device.index == 1
    assert device.name == "MacBook Air Microphone"


def test_resolve_device_by_index(fake_sd):
    device = resolve_device(0)
    assert device.name == "iPhone Microphone"


def test_resolve_device_by_name_substring(fake_sd):
    device = resolve_device("macbook")
    assert device.index == 1


def test_resolve_device_unknown_name_raises(fake_sd):
    with pytest.raises(DeviceError):
        resolve_device("nonexistent device")


def test_resolve_device_unknown_index_raises(fake_sd):
    with pytest.raises(DeviceError):
        resolve_device(99)


def test_resolve_device_falls_back_to_last_remembered(fake_sd, tmp_path):
    state_path = tmp_path / "device.json"
    save_last_device(0, state_path=state_path)
    device = resolve_device(state_path=state_path)
    assert device.index == 0


def test_resolve_device_falls_back_to_default_when_no_state(fake_sd, tmp_path):
    state_path = tmp_path / "device.json"
    device = resolve_device(state_path=state_path)
    assert device.index == 1


def test_save_and_load_last_device_roundtrip(tmp_path):
    state_path = tmp_path / "nested" / "device.json"
    save_last_device(5, state_path=state_path)
    assert load_last_device(state_path=state_path) == 5


def test_load_last_device_missing_file_returns_none(tmp_path):
    assert load_last_device(state_path=tmp_path / "missing.json") is None


def test_load_last_device_corrupt_file_returns_none(tmp_path):
    state_path = tmp_path / "device.json"
    state_path.write_text("not json")
    assert load_last_device(state_path=state_path) is None


def test_detect_loopback_device_none_found(fake_sd):
    assert detect_loopback_device() is None


def test_detect_loopback_device_found(monkeypatch):
    import voice_prompter.audio.devices as devices_module

    monkeypatch.setattr(devices_module.sd, "query_devices", lambda: _FAKE_DEVICES_WITH_LOOPBACK)
    device = detect_loopback_device()
    assert device is not None
    assert "blackhole" in device.name.lower()


def test_input_device_is_frozen():
    device = InputDevice(index=0, name="x", default_samplerate=16000.0, max_input_channels=1)
    with pytest.raises(AttributeError):
        device.index = 1
