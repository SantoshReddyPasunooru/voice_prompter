import pytest
from pynput import keyboard

from voice_prompter.audio.hotkey import DEFAULT_HOTKEY_NAME, PushToTalkListener, parse_hotkey


def test_parse_default_hotkey():
    assert parse_hotkey(DEFAULT_HOTKEY_NAME) == keyboard.Key.cmd_r


def test_parse_unknown_hotkey_raises():
    with pytest.raises(ValueError, match="Unknown hotkey"):
        parse_hotkey("not_a_real_key")


def test_press_then_release_fires_both_callbacks():
    events = []
    listener = PushToTalkListener(
        keyboard.Key.cmd_r, lambda: events.append("start"), lambda: events.append("end")
    )
    listener.handle_press(keyboard.Key.cmd_r)
    listener.handle_release(keyboard.Key.cmd_r)
    assert events == ["start", "end"]


def test_repeated_press_without_release_fires_once():
    events = []
    listener = PushToTalkListener(
        keyboard.Key.cmd_r, lambda: events.append("start"), lambda: events.append("end")
    )
    listener.handle_press(keyboard.Key.cmd_r)
    listener.handle_press(keyboard.Key.cmd_r)  # key auto-repeat
    listener.handle_press(keyboard.Key.cmd_r)
    assert events == ["start"]


def test_other_keys_are_ignored():
    events = []
    listener = PushToTalkListener(
        keyboard.Key.cmd_r, lambda: events.append("start"), lambda: events.append("end")
    )
    listener.handle_press(keyboard.Key.alt_r)
    listener.handle_release(keyboard.Key.alt_r)
    assert events == []


def test_release_without_press_does_not_fire_end():
    events = []
    listener = PushToTalkListener(
        keyboard.Key.cmd_r, lambda: events.append("start"), lambda: events.append("end")
    )
    listener.handle_release(keyboard.Key.cmd_r)
    assert events == []


def test_pressed_flag_tracks_state():
    listener = PushToTalkListener(keyboard.Key.cmd_r, lambda: None, lambda: None)
    assert listener.pressed is False
    listener.handle_press(keyboard.Key.cmd_r)
    assert listener.pressed is True
    listener.handle_release(keyboard.Key.cmd_r)
    assert listener.pressed is False
