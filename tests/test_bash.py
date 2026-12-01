from __future__ import annotations

import pytest
from google.adk.tools.bash_tool import ExecuteBashTool

from voice_prompter.tools.bash import (
    _matches_safe_prefix,
    build_confirmed_bash_tool,
    build_safe_bash_tools,
)
from voice_prompter.tools.safety import AllowList, SafetyError


@pytest.fixture
def allow_list(tmp_path):
    return AllowList.from_paths([str(tmp_path)])


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("ls -la", True),
        ("ls", True),
        ("git status", True),
        ("git status --short", True),
        ("git log -5", True),
        ("pytest -k foo", True),
        ("ruff check src/", True),
        ("open -a Cursor /Users/me/project", True),
        ("open -a TextEdit /tmp/notes.txt", True),
        ("open /tmp/some-folder", True),
        ("open -R /tmp/some-file.txt", True),
        ("mdfind resume", True),
        ("mdfind -name resume.pdf", True),
        # Must not prefix-match into a different, unrelated binary.
        ("lsof -i :8765", False),
        ("gitk", False),
        ("openssl version", False),
        ("mdfind-wrapper", False),
        # Not on the list at all.
        ("rm -rf /", False),
        ("curl https://example.com", False),
        ("git push", False),
        ("sed -i s/a/b/ file.py", False),
        ("", False),
    ],
)
def test_matches_safe_prefix(command, expected):
    assert _matches_safe_prefix(command) is expected


def test_build_safe_bash_tools_returns_one_tool():
    tools = build_safe_bash_tools(AllowList.from_paths(["/tmp"]))
    assert len(tools) == 1


def test_safe_bash_tool_runs_an_allowed_command(allow_list, tmp_path):
    (run_safe_bash_tool,) = build_safe_bash_tools(allow_list)
    (tmp_path / "hello.txt").write_text("hi")
    result = run_safe_bash_tool("ls", str(tmp_path))
    assert "error" not in result
    assert "hello.txt" in result["stdout"]
    assert result["returncode"] == 0


def test_safe_bash_tool_refuses_a_command_not_on_the_list(allow_list, tmp_path):
    (run_safe_bash_tool,) = build_safe_bash_tools(allow_list)
    result = run_safe_bash_tool("rm -rf .", str(tmp_path))
    assert "error" in result
    assert "safe list" in result["error"]


def test_safe_bash_tool_refuses_a_root_outside_the_allow_list(allow_list, tmp_path):
    (run_safe_bash_tool,) = build_safe_bash_tools(allow_list)
    outside = tmp_path.parent
    with pytest.raises(SafetyError):
        run_safe_bash_tool("ls", str(outside))


def test_safe_bash_tool_reports_a_nonzero_returncode(allow_list, tmp_path):
    (run_safe_bash_tool,) = build_safe_bash_tools(allow_list)
    result = run_safe_bash_tool("ls /no/such/path/at/all", str(tmp_path))
    assert result["returncode"] != 0


def test_safe_bash_tool_allows_open_by_default(allow_list, tmp_path, monkeypatch):
    # subprocess.run is mocked -- this must NOT actually open a real app
    # during a test run.
    import voice_prompter.tools.bash as bash_module

    class _FakeResult:
        returncode = 0
        stdout = ""
        stderr = ""

    monkeypatch.setattr(bash_module.subprocess, "run", lambda *a, **k: _FakeResult())
    (run_safe_bash_tool,) = build_safe_bash_tools(allow_list)
    result = run_safe_bash_tool("open -a TextEdit", str(tmp_path))
    assert "error" not in result


def test_safe_bash_tool_refuses_open_when_include_open_is_false(allow_list, tmp_path):
    # Live-verified bug: context_gatherer/clarifier/reprompter's shared
    # instance (pipeline.py passes include_open=False) must not be able
    # to silently open/launch something while "just gathering context"
    # -- that's a real action, and only the executor should take it (and
    # correctly report having done so).
    (run_safe_bash_tool,) = build_safe_bash_tools(allow_list, include_open=False)
    result = run_safe_bash_tool("open -a TextEdit", str(tmp_path))
    assert "error" in result
    assert "safe list" in result["error"]


def test_safe_bash_tool_still_allows_reads_when_include_open_is_false(allow_list, tmp_path):
    (run_safe_bash_tool,) = build_safe_bash_tools(allow_list, include_open=False)
    (tmp_path / "hello.txt").write_text("hi")
    result = run_safe_bash_tool("ls", str(tmp_path))
    assert "error" not in result
    assert "hello.txt" in result["stdout"]


def test_safe_bash_tool_docstring_reflects_include_open(allow_list):
    (with_open,) = build_safe_bash_tools(allow_list)
    (without_open,) = build_safe_bash_tools(allow_list, include_open=False)
    assert "open" in with_open.__doc__
    assert "Does NOT include `open`" in without_open.__doc__


def test_build_confirmed_bash_tool_returns_an_execute_bash_tool(allow_list):
    tool = build_confirmed_bash_tool(allow_list)
    assert isinstance(tool, ExecuteBashTool)
    assert tool.name == "execute_bash"


def test_build_confirmed_bash_tool_workspace_is_the_first_allowed_root(tmp_path):
    allow_list = AllowList.from_paths([str(tmp_path), "/tmp"])
    tool = build_confirmed_bash_tool(allow_list)
    assert tool._workspace == allow_list.roots[0]
