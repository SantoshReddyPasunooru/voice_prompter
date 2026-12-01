from __future__ import annotations

from voice_prompter.tools.system_controls import build_system_control_tools


def _tools_by_name() -> dict:
    return {fn.__name__: fn for fn in build_system_control_tools()}


def test_build_system_control_tools_returns_eleven_tools():
    tools = build_system_control_tools()
    assert len(tools) == 11


class _FakeResult:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def test_get_battery_status_parses_real_pmset_output(monkeypatch):
    import voice_prompter.tools.system_controls as module

    output = (
        "Now drawing from 'AC Power'\n"
        " -InternalBattery-0 (id=21364835)\t87%; finishing charge; 0:00 remaining present: true\n"
    )
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: _FakeResult(stdout=output))
    result = _tools_by_name()["get_battery_status"]()
    assert result == {
        "percentage": 87,
        "charging_status": "finishing charge",
        "power_source": "AC Power",
    }


def test_get_battery_status_reports_no_battery_found(monkeypatch):
    import voice_prompter.tools.system_controls as module

    monkeypatch.setattr(
        module.subprocess, "run", lambda *a, **k: _FakeResult(stdout="No batteries available.\n")
    )
    result = _tools_by_name()["get_battery_status"]()
    assert "error" in result


def test_get_volume_parses_osascript_output(monkeypatch):
    import voice_prompter.tools.system_controls as module

    calls = iter([_FakeResult(stdout="31\n"), _FakeResult(stdout="false\n")])
    monkeypatch.setattr(module, "_run_osascript", lambda script: next(calls))
    result = _tools_by_name()["get_volume"]()
    assert result == {"volume": 31, "muted": False}


def test_set_volume_clamps_out_of_range_values(monkeypatch):
    import voice_prompter.tools.system_controls as module

    captured = {}

    def fake_run_osascript(script):
        captured["script"] = script
        return _FakeResult()

    monkeypatch.setattr(module, "_run_osascript", fake_run_osascript)
    result = _tools_by_name()["set_volume"](150)
    assert result == {"volume": 100}
    assert "100" in captured["script"]


def test_set_mute_runs_the_expected_script(monkeypatch):
    import voice_prompter.tools.system_controls as module

    captured = {}

    def fake_run_osascript(script):
        captured["script"] = script
        return _FakeResult()

    monkeypatch.setattr(module, "_run_osascript", fake_run_osascript)
    result = _tools_by_name()["set_mute"](True)
    assert result == {"muted": True}
    assert captured["script"] == "set volume output muted true"


def test_get_wifi_status_parses_network_and_power(monkeypatch):
    import voice_prompter.tools.system_controls as module

    results = iter(
        [
            _FakeResult(stdout="Wi-Fi Power (en0): On\n"),
            _FakeResult(stdout="Current Wi-Fi Network: HomeNet\n"),
        ]
    )
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: next(results))
    result = _tools_by_name()["get_wifi_status"]()
    assert result == {"power": "on", "network": "HomeNet"}


def test_get_wifi_status_reports_no_network_when_not_associated(monkeypatch):
    import voice_prompter.tools.system_controls as module

    results = iter(
        [
            _FakeResult(stdout="Wi-Fi Power (en0): On\n"),
            _FakeResult(stdout="You are not associated with an AirPort network.\n"),
        ]
    )
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: next(results))
    result = _tools_by_name()["get_wifi_status"]()
    assert result == {"power": "on", "network": None}


def test_set_wifi_power_runs_the_expected_command(monkeypatch):
    import voice_prompter.tools.system_controls as module

    captured = {}

    def fake_run(command, **_kwargs):
        captured["command"] = command
        return _FakeResult()

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    result = _tools_by_name()["set_wifi_power"](False)
    assert result == {"power": "off"}
    assert captured["command"] == ["networksetup", "-setairportpower", "en0", "off"]


def test_sleep_display_runs_the_expected_command(monkeypatch):
    import voice_prompter.tools.system_controls as module

    captured = {}

    def fake_run(command, **_kwargs):
        captured["command"] = command
        return _FakeResult()

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    result = _tools_by_name()["sleep_display"]()
    assert result == {"slept": True}
    assert captured["command"] == ["pmset", "displaysleepnow"]


def test_sleep_display_reports_a_nonzero_returncode(monkeypatch):
    import voice_prompter.tools.system_controls as module

    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda *a, **k: _FakeResult(returncode=1, stderr="failed"),
    )
    result = _tools_by_name()["sleep_display"]()
    assert result == {"error": "failed"}


def test_lock_screen_runs_the_expected_command(monkeypatch):
    import voice_prompter.tools.system_controls as module

    captured = {}

    def fake_run(command, **_kwargs):
        captured["command"] = command
        return _FakeResult()

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    result = _tools_by_name()["lock_screen"]()
    assert result == {"locked": True}
    assert captured["command"][-1] == "-suspend"
    assert "CGSession" in captured["command"][0]


def test_lock_screen_reports_a_nonzero_returncode(monkeypatch):
    import voice_prompter.tools.system_controls as module

    monkeypatch.setattr(
        module.subprocess,
        "run",
        lambda *a, **k: _FakeResult(returncode=1, stderr="failed"),
    )
    result = _tools_by_name()["lock_screen"]()
    assert result == {"error": "failed"}


def test_take_desktop_screenshot_uses_the_default_desktop_path(monkeypatch):
    import voice_prompter.tools.system_controls as module

    captured = {}

    def fake_run(command, **_kwargs):
        captured["command"] = command
        return _FakeResult()

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    result = _tools_by_name()["take_desktop_screenshot"]()
    assert "saved_to" in result
    assert captured["command"][0] == "screencapture"
    assert "Desktop" in captured["command"][-1]


def test_take_desktop_screenshot_honors_an_explicit_path(monkeypatch):
    import voice_prompter.tools.system_controls as module

    captured = {}

    def fake_run(command, **_kwargs):
        captured["command"] = command
        return _FakeResult()

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    result = _tools_by_name()["take_desktop_screenshot"]("/tmp/shot.png")
    assert result == {"saved_to": "/tmp/shot.png"}
    assert captured["command"] == ["screencapture", "-x", "/tmp/shot.png"]


def test_copy_text_to_clipboard_delegates_to_delivery(monkeypatch):
    import voice_prompter.tools.system_controls as module

    captured = {}
    monkeypatch.setattr(module, "copy_to_clipboard", lambda text: captured.setdefault("text", text))
    result = _tools_by_name()["copy_text_to_clipboard"]("hello")
    assert result == {"copied": True}
    assert captured["text"] == "hello"


def test_copy_text_to_clipboard_reports_a_delivery_error(monkeypatch):
    import voice_prompter.tools.system_controls as module
    from voice_prompter.delivery import DeliveryError

    def raise_error(text):
        raise DeliveryError("could not copy")

    monkeypatch.setattr(module, "copy_to_clipboard", raise_error)
    result = _tools_by_name()["copy_text_to_clipboard"]("hello")
    assert result == {"error": "could not copy"}


def test_read_clipboard_text_returns_pbpaste_output(monkeypatch):
    import voice_prompter.tools.system_controls as module

    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: _FakeResult(stdout="copied text"))
    result = _tools_by_name()["read_clipboard_text"]()
    assert result == {"text": "copied text"}
