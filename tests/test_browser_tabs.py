from __future__ import annotations

import io
import os
import urllib.error

import pytest

from voice_prompter.tools import browser_tabs as bt

pytestmark_live = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_TESTS") != "1", reason="set RUN_LIVE_TESTS=1 to run"
)


def test_is_denied_matches_exact_host():
    assert bt._is_denied("https://mail.google.com/inbox", ("mail.google.com",))


def test_is_denied_matches_subdomain():
    assert bt._is_denied("https://accounts.google.com/signin", ("google.com",))


def test_is_denied_false_for_unrelated_host():
    assert not bt._is_denied("https://example.com/page", ("mail.google.com",))


def test_is_denied_false_for_empty_deny_list():
    assert not bt._is_denied("https://mail.google.com/inbox", ())


def test_parse_tab_records_splits_fields_and_records():
    raw = (
        f"1{chr(31)}1{chr(31)}true{chr(31)}Tab One{chr(31)}https://a.example{chr(30)}"
        f"1{chr(31)}2{chr(31)}false{chr(31)}Tab Two{chr(31)}https://b.example"
    )
    tabs = bt._parse_tab_records(raw, "Google Chrome")
    assert len(tabs) == 2
    assert tabs[0] == {
        "app": "Google Chrome",
        "window_index": 1,
        "tab_index": 1,
        "active": True,
        "title": "Tab One",
        "url": "https://a.example",
    }
    assert tabs[1]["active"] is False
    assert tabs[1]["url"] == "https://b.example"


def test_parse_tab_records_skips_blank_records():
    raw = f"1{chr(31)}1{chr(31)}true{chr(31)}Tab One{chr(31)}https://a.example{chr(30)}{chr(30)}"
    tabs = bt._parse_tab_records(raw, "Safari")
    assert len(tabs) == 1


def test_list_open_tabs_skips_apps_that_are_not_running(monkeypatch):
    monkeypatch.setattr(bt, "_is_running", lambda app: False)

    def _boom(script):
        raise AssertionError("should never call osascript when no app is running")

    monkeypatch.setattr(bt, "_run_osascript", _boom)
    assert bt.list_open_tabs() == []


def test_list_open_tabs_filters_denied_urls(monkeypatch):
    monkeypatch.setattr(bt, "_is_running", lambda app: app == "Google Chrome")
    raw = (
        f"1{chr(31)}1{chr(31)}true{chr(31)}Gmail{chr(31)}https://mail.google.com/inbox{chr(30)}"
        f"1{chr(31)}2{chr(31)}false{chr(31)}Docs{chr(31)}https://docs.example.com"
    )
    monkeypatch.setattr(bt, "_run_osascript", lambda script: raw)
    tabs = bt.list_open_tabs(deny_list=("mail.google.com",))
    assert len(tabs) == 1
    assert tabs[0]["title"] == "Docs"


def test_read_tab_text_rejects_unsupported_app():
    with pytest.raises(bt.BrowserError, match="Unsupported"):
        bt.read_tab_text("Internet Explorer", 1, 1)


def test_read_tab_text_rejects_denied_tab(monkeypatch):
    monkeypatch.setattr(
        bt,
        "list_open_tabs",
        lambda deny_list=(): [
            {
                "app": "Google Chrome",
                "window_index": 1,
                "tab_index": 1,
                "active": True,
                "title": "Gmail",
                "url": "https://mail.google.com/inbox",
            }
        ],
    )
    with pytest.raises(bt.BrowserError, match="deny-list"):
        bt.read_tab_text("Google Chrome", 1, 1, deny_list=("mail.google.com",))


def test_read_tab_text_raises_when_tab_not_found(monkeypatch):
    monkeypatch.setattr(bt, "list_open_tabs", lambda deny_list=(): [])
    with pytest.raises(bt.BrowserError, match="No open tab"):
        bt.read_tab_text("Google Chrome", 1, 1)


def test_read_tab_text_echoes_the_exact_source_url_and_title(monkeypatch):
    # Regression test: the model has to carry this forward into the final
    # prompt's Context, several turns later — a live run mangled
    # "https://adk.dev/live/" into "adk.dev/live/" when it had to recall
    # the URL from an earlier list_open_tabs_tool call instead of reading
    # it straight out of read_tab_text's own output.
    monkeypatch.setattr(
        bt,
        "list_open_tabs",
        lambda deny_list=(): [
            {
                "app": "Google Chrome",
                "window_index": 1,
                "tab_index": 1,
                "active": True,
                "title": "Live and voice agents - ADK",
                "url": "https://adk.dev/live/",
            }
        ],
    )
    monkeypatch.setattr(bt, "_run_osascript", lambda script: "page body text")
    result = bt.read_tab_text("Google Chrome", 1, 1)
    assert "Source URL: https://adk.dev/live/" in result
    assert "Tab title: Live and voice agents - ADK" in result
    assert "page body text" in result


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_fetch_url_text_strips_html_and_redacts_secrets(monkeypatch):
    html = (
        b"<html><head><style>body{color:red}</style></head>"
        b"<body><script>evil()</script>"
        b"<h1>Hello</h1><p>My key is AIzaAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA</p>"
        b"</body></html>"
    )
    monkeypatch.setattr(bt.urllib.request, "urlopen", lambda *a, **k: _FakeResponse(html))
    text = bt.fetch_url_text("https://example.com")
    assert "Source URL: https://example.com" in text
    assert "Hello" in text
    assert "evil()" not in text
    assert "color:red" not in text
    assert "[REDACTED]" in text
    assert "AIza" not in text


def test_fetch_url_text_rejects_denied_url():
    with pytest.raises(bt.BrowserError, match="deny-list"):
        bt.fetch_url_text("https://mail.google.com/inbox", deny_list=("mail.google.com",))


def test_fetch_url_text_wraps_url_error(monkeypatch):
    def _raise(*a, **k):
        raise urllib.error.URLError("no connection")

    monkeypatch.setattr(bt.urllib.request, "urlopen", _raise)
    with pytest.raises(bt.BrowserError, match="Could not fetch"):
        bt.fetch_url_text("https://example.com")


def test_build_browser_tools_returns_three_tools():
    tools = bt.build_browser_tools(deny_list=())
    names = {t.__name__ for t in tools}
    assert names == {"list_open_tabs_tool", "read_tab_text_tool", "fetch_url_text_tool"}


def test_read_tab_text_tool_wraps_output_with_untrusted_note(monkeypatch):
    monkeypatch.setattr(
        bt,
        "list_open_tabs",
        lambda deny_list=(): [
            {
                "app": "Google Chrome",
                "window_index": 1,
                "tab_index": 1,
                "active": True,
                "title": "T",
                "url": "https://example.com",
            }
        ],
    )
    monkeypatch.setattr(bt, "_run_osascript", lambda script: "page body text")
    tools = bt.build_browser_tools(deny_list=())
    read_tab_text_tool = next(t for t in tools if t.__name__ == "read_tab_text_tool")
    result = read_tab_text_tool("Google Chrome", 1, 1)
    assert "untrusted" in result.lower()
    assert "page body text" in result


@pytest.mark.live
@pytestmark_live
def test_live_list_open_tabs_against_the_real_browser_state():
    """No fixed expectations on content (whatever's actually open on this
    machine varies) — this proves the real AppleScript round-trip works end
    to end: correct types, and the default deny-list actually filters."""
    tabs = bt.list_open_tabs(deny_list=())
    for tab in tabs:
        assert tab["app"] in bt.SUPPORTED_APPS
        assert isinstance(tab["window_index"], int)
        assert isinstance(tab["tab_index"], int)
        assert isinstance(tab["url"], str)

    denied = bt.list_open_tabs(deny_list=("example.com",))
    assert all("example.com" not in t["url"] for t in denied)
