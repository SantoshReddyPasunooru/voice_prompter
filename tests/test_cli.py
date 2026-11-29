from voice_prompter.cli import _message_with_root, _tabs_overview


def test_message_with_root_prepends_the_path():
    message = _message_with_root("fix the bug", "/Users/x/myproject")
    assert message == "My project is at /Users/x/myproject. fix the bug"


def test_message_with_root_preserves_original_text_verbatim():
    message = _message_with_root("Make it shorter.", "/tmp/project")
    assert message.endswith("Make it shorter.")


def test_message_with_root_omits_tabs_overview_by_default():
    message = _message_with_root("fix the bug", "/tmp/project")
    assert "browser tabs" not in message.lower()


def test_message_with_root_includes_tabs_overview_when_given():
    message = _message_with_root(
        "fix the bug", "/tmp/project", tabs_overview="Your currently open browser tabs:\n- X"
    )
    assert "Your currently open browser tabs:\n- X" in message
    assert message.endswith("fix the bug")


def test_tabs_overview_empty_when_list_open_tabs_raises(monkeypatch):
    import voice_prompter.tools.browser_tabs as bt

    def _boom(deny_list):
        raise bt.BrowserError("no automation permission")

    monkeypatch.setattr(bt, "list_open_tabs", _boom)
    assert _tabs_overview(()) == ""


def test_tabs_overview_empty_when_no_tabs_open(monkeypatch):
    import voice_prompter.tools.browser_tabs as bt

    monkeypatch.setattr(bt, "list_open_tabs", lambda deny_list: [])
    assert _tabs_overview(()) == ""


def test_tabs_overview_lists_title_and_url(monkeypatch):
    import voice_prompter.tools.browser_tabs as bt

    monkeypatch.setattr(
        bt,
        "list_open_tabs",
        lambda deny_list: [
            {
                "app": "Google Chrome",
                "window_index": 1,
                "tab_index": 1,
                "active": True,
                "title": "Example Page",
                "url": "https://example.com",
            }
        ],
    )
    overview = _tabs_overview(())
    assert "Example Page" in overview
    assert "https://example.com" in overview
    assert "Google Chrome" in overview
