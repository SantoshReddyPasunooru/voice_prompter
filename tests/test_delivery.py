import subprocess

import pytest

from voice_prompter.delivery import (
    DeliveryError,
    copy_to_clipboard,
    paste_into_active_app,
    save_to_file,
)


def test_save_to_file_writes_content(tmp_path):
    path = tmp_path / "out.txt"
    result = save_to_file("hello world", path)
    assert result == path
    assert path.read_text() == "hello world"


def test_save_to_file_expands_user(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    result = save_to_file("content", "~/out.txt")
    assert result == tmp_path / "out.txt"
    assert result.read_text() == "content"


def test_copy_to_clipboard_round_trip():
    # Real pbcopy/pbpaste round trip — local-only, no network, safe to run
    # for real rather than mocking subprocess.
    marker = "voice_prompter test marker 8f3a1c"
    copy_to_clipboard(marker)
    result = subprocess.run(["pbpaste"], capture_output=True, text=True, check=True)
    assert result.stdout == marker


def test_copy_to_clipboard_translates_failure(monkeypatch):
    def _raise(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "pbcopy")

    monkeypatch.setattr(subprocess, "run", _raise)
    with pytest.raises(DeliveryError, match="clipboard"):
        copy_to_clipboard("x")


def test_paste_into_active_app_translates_failure(monkeypatch):
    # Never invoke the real osascript here — it would send a live Cmd+V
    # keystroke to whatever app has focus during the test run.
    def _raise(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "osascript")

    monkeypatch.setattr(subprocess, "run", _raise)
    with pytest.raises(DeliveryError, match="Accessibility"):
        paste_into_active_app()
