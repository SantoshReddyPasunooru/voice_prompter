import pytest

from voice_prompter.tools.safety import (
    AllowList,
    SafetyError,
    is_blocked_filename,
    is_probably_binary,
    load_gitignore_spec,
    redact_secrets,
)


def test_redact_google_api_key():
    text = "GOOGLE_API_KEY=AQ.Ab8RN6LsXz6V-KADfy7lCa37XSBmc7N01e4WRKtA2xOdIZiFmA"
    assert "AQ." not in redact_secrets(text)
    assert "[REDACTED]" in redact_secrets(text)


def test_redact_openrouter_key():
    text = "OPENROUTER_API_KEY=sk-or-v1-f4e0b73e5e0c9547852c8be59530ad6173ae7"
    redacted = redact_secrets(text)
    assert "f4e0b73e" not in redacted
    assert "[REDACTED]" in redacted


def test_redact_jwt():
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9Pl"
    assert redact_secrets(f"token: {jwt}") == "token: [REDACTED]"


def test_redact_leaves_ordinary_code_alone():
    code = "def add(a, b):\n    return a + b\n"
    assert redact_secrets(code) == code


@pytest.mark.parametrize(
    "name",
    [".env", ".env.local", "id_rsa", "id_rsa.pub", "secret.pem", "credentials.json", "x.keychain"],
)
def test_is_blocked_filename(name):
    assert is_blocked_filename(name)


@pytest.mark.parametrize("name", ["main.py", "README.md", "pyproject.toml"])
def test_is_not_blocked_filename(name):
    assert not is_blocked_filename(name)


def test_env_example_is_blocked_too():
    # The roadmap's rule is ".env*" (any variant) — stricter than necessary
    # for .env.example specifically, but safer as a default: a real secret
    # variant (.env.production, .env.local) must never slip through.
    assert is_blocked_filename(".env.example")
    assert is_blocked_filename(".env")


def test_is_probably_binary(tmp_path):
    binary = tmp_path / "data.bin"
    binary.write_bytes(b"\x00\x01\x02\xff")
    text = tmp_path / "data.txt"
    text.write_text("hello world")
    assert is_probably_binary(binary)
    assert not is_probably_binary(text)


def test_allow_list_rejects_root_and_home(tmp_path):
    with pytest.raises(SafetyError):
        AllowList.from_paths(["/"])


def test_allow_list_check_inside_root(tmp_path):
    (tmp_path / "sub").mkdir()
    allow_list = AllowList.from_paths([str(tmp_path)])
    resolved = allow_list.check(tmp_path / "sub")
    assert resolved == (tmp_path / "sub").resolve()


def test_allow_list_check_outside_root_raises(tmp_path):
    allow_list = AllowList.from_paths([str(tmp_path / "project")])
    with pytest.raises(SafetyError):
        allow_list.check(tmp_path / "other")


def test_allow_list_blocks_ssh_dir_even_inside_root(tmp_path):
    ssh_dir = tmp_path / ".ssh"
    ssh_dir.mkdir()
    allow_list = AllowList.from_paths([str(tmp_path)])
    with pytest.raises(SafetyError):
        allow_list.check(ssh_dir / "id_rsa")


def test_load_gitignore_spec_none_when_missing(tmp_path):
    assert load_gitignore_spec(tmp_path) is None


def test_load_gitignore_spec_matches(tmp_path):
    (tmp_path / ".gitignore").write_text("node_modules/\n*.pyc\n")
    spec = load_gitignore_spec(tmp_path)
    assert spec is not None
    assert spec.match_file("node_modules/foo.js")
    assert spec.match_file("a.pyc")
    assert not spec.match_file("src/app.py")
