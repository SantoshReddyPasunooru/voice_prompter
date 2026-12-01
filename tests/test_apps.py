from __future__ import annotations

import pytest

from voice_prompter.tools.apps import _best_match, build_app_tools


@pytest.mark.parametrize(
    ("query", "candidates", "expected"),
    [
        ("chrome", ["Google Chrome", "Safari", "Cursor"], "Google Chrome"),
        ("code", ["Visual Studio Code", "Safari"], "Visual Studio Code"),
        ("cursor", ["Cursor", "Google Chrome"], "Cursor"),
        # Case-insensitive.
        ("CHROME", ["Google Chrome"], "Google Chrome"),
        # Ties go to the shortest candidate name.
        ("anydesk", ["AnyDesk", "AnyDesk 2"], "AnyDesk"),
        # No match at all.
        ("nonexistent app xyz", ["Google Chrome", "Safari"], None),
        ("", ["Google Chrome"], None),
    ],
)
def test_best_match(query, candidates, expected):
    assert _best_match(query, candidates) == expected


def test_build_app_tools_returns_three_tools():
    # open_application_tool, activate_app, quit_app (Phase 19).
    tools = build_app_tools()
    assert len(tools) == 3


def test_open_application_tool_reports_an_error_for_an_unknown_app(monkeypatch):
    import voice_prompter.tools.apps as apps_module

    monkeypatch.setattr(apps_module, "_list_installed_apps", lambda: ["Safari", "Cursor"])
    open_application_tool, _activate_app, _quit_app = build_app_tools()
    result = open_application_tool("definitely not a real installed app")
    assert "error" in result
    assert "No installed application" in result["error"]
    # The fallback instruction lives in the tool's own response -- proven
    # more reliable than instruction text alone at steering what the
    # model does next (see executor.py's budget/category-lock messages).
    assert "open it in the browser instead" in result["error"]


def test_open_application_tool_matches_and_opens(monkeypatch):
    import voice_prompter.tools.apps as apps_module

    monkeypatch.setattr(apps_module, "_list_installed_apps", lambda: ["Google Chrome", "Safari"])

    captured_command = {}

    class _FakeResult:
        returncode = 0
        stderr = ""

    def fake_run(command, **_kwargs):
        captured_command["value"] = command
        return _FakeResult()

    monkeypatch.setattr(apps_module.subprocess, "run", fake_run)
    open_application_tool, _activate_app, _quit_app = build_app_tools()
    result = open_application_tool("chrome")

    assert result == {"opened": "Google Chrome"}
    assert captured_command["value"] == ["open", "-a", "Google Chrome"]


def test_open_application_tool_passes_a_path_argument(monkeypatch):
    import voice_prompter.tools.apps as apps_module

    monkeypatch.setattr(apps_module, "_list_installed_apps", lambda: ["Cursor"])

    captured_command = {}

    class _FakeResult:
        returncode = 0
        stderr = ""

    def fake_run(command, **_kwargs):
        captured_command["value"] = command
        return _FakeResult()

    monkeypatch.setattr(apps_module.subprocess, "run", fake_run)
    open_application_tool, _activate_app, _quit_app = build_app_tools()
    result = open_application_tool("cursor", path="/tmp/my-project")

    assert result == {"opened": "Cursor"}
    assert captured_command["value"] == ["open", "-a", "Cursor", "/tmp/my-project"]


def test_open_application_tool_reports_a_nonzero_returncode(monkeypatch):
    import voice_prompter.tools.apps as apps_module

    monkeypatch.setattr(apps_module, "_list_installed_apps", lambda: ["Cursor"])

    class _FakeResult:
        returncode = 1
        stderr = "something went wrong"

    monkeypatch.setattr(apps_module.subprocess, "run", lambda *a, **k: _FakeResult())
    open_application_tool, _activate_app, _quit_app = build_app_tools()
    result = open_application_tool("cursor")
    assert result == {"error": "something went wrong"}


def test_activate_app_reports_an_error_for_an_unknown_app(monkeypatch):
    import voice_prompter.tools.apps as apps_module

    monkeypatch.setattr(apps_module, "_list_installed_apps", lambda: ["Safari"])
    _open, activate_app, _quit = build_app_tools()
    result = activate_app("definitely not a real installed app")
    assert "error" in result
    assert "No installed application" in result["error"]


def test_activate_app_runs_an_if_running_then_activate_script(monkeypatch):
    import voice_prompter.tools.apps as apps_module

    monkeypatch.setattr(apps_module, "_list_installed_apps", lambda: ["TextEdit"])

    captured_command = {}

    class _FakeResult:
        returncode = 0
        stderr = ""

    def fake_run(command, **_kwargs):
        captured_command["value"] = command
        return _FakeResult()

    monkeypatch.setattr(apps_module.subprocess, "run", fake_run)
    _open, activate_app, _quit = build_app_tools()
    result = activate_app("textedit")

    assert result == {"activated": "TextEdit"}
    assert captured_command["value"] == [
        "osascript",
        "-e",
        'tell application "TextEdit" to if it is running then activate',
    ]


def test_activate_app_reports_a_nonzero_returncode(monkeypatch):
    import voice_prompter.tools.apps as apps_module

    monkeypatch.setattr(apps_module, "_list_installed_apps", lambda: ["TextEdit"])

    class _FakeResult:
        returncode = 1
        stderr = "something went wrong"

    monkeypatch.setattr(apps_module.subprocess, "run", lambda *a, **k: _FakeResult())
    _open, activate_app, _quit = build_app_tools()
    result = activate_app("textedit")
    assert result == {"error": "something went wrong"}


def test_quit_app_reports_an_error_for_an_unknown_app(monkeypatch):
    import voice_prompter.tools.apps as apps_module

    monkeypatch.setattr(apps_module, "_list_installed_apps", lambda: ["Safari"])
    _open, _activate, quit_app = build_app_tools()
    result = quit_app("definitely not a real installed app")
    assert "error" in result
    assert "No installed application" in result["error"]


def test_quit_app_runs_a_quit_script(monkeypatch):
    import voice_prompter.tools.apps as apps_module

    monkeypatch.setattr(apps_module, "_list_installed_apps", lambda: ["TextEdit"])

    captured_command = {}

    class _FakeResult:
        returncode = 0
        stderr = ""

    def fake_run(command, **_kwargs):
        captured_command["value"] = command
        return _FakeResult()

    monkeypatch.setattr(apps_module.subprocess, "run", fake_run)
    _open, _activate, quit_app = build_app_tools()
    result = quit_app("textedit")

    assert result == {"quit": "TextEdit"}
    assert captured_command["value"] == [
        "osascript",
        "-e",
        'tell application "TextEdit" to quit',
    ]


def test_quit_app_reports_a_nonzero_returncode(monkeypatch):
    import voice_prompter.tools.apps as apps_module

    monkeypatch.setattr(apps_module, "_list_installed_apps", lambda: ["TextEdit"])

    class _FakeResult:
        returncode = 1
        stderr = "something went wrong"

    monkeypatch.setattr(apps_module.subprocess, "run", lambda *a, **k: _FakeResult())
    _open, _activate, quit_app = build_app_tools()
    result = quit_app("textedit")
    assert result == {"error": "something went wrong"}


def test_list_installed_apps_against_the_real_filesystem():
    # Live smoke test, not mocked -- confirms the real scan actually finds
    # something on a real macOS machine (every dev/CI machine running this
    # suite has at least Safari or Finder-adjacent system apps installed).
    from voice_prompter.tools.apps import _list_installed_apps

    apps = _list_installed_apps()
    assert len(apps) > 0
    assert all(not name.endswith(".app") for name in apps)
