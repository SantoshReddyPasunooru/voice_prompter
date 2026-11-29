from voice_prompter.cli import _message_with_root


def test_message_with_root_prepends_the_path():
    message = _message_with_root("fix the bug", "/Users/x/myproject")
    assert message == "My project is at /Users/x/myproject. fix the bug"


def test_message_with_root_preserves_original_text_verbatim():
    message = _message_with_root("Make it shorter.", "/tmp/project")
    assert message.endswith("Make it shorter.")
