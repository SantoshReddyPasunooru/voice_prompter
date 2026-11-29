import pytest

from voice_prompter.tools.fs_tools import (
    build_context_tools,
    get_project_tree,
    project_summary,
    read_file,
    search_files,
)
from voice_prompter.tools.safety import AllowList, SafetyError


@pytest.fixture
def sample_project(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\n')
    (tmp_path / "README.md").write_text("# Demo\n\nA sample project.\n")
    (tmp_path / ".env").write_text("GOOGLE_API_KEY=AQ.supersecretvalue1234567890\n")
    (tmp_path / ".gitignore").write_text("node_modules/\n*.pyc\n")

    src = tmp_path / "src"
    src.mkdir()
    (src / "auth_service.py").write_text("def login(user):\n    return check_password(user)\n")
    (src / "legacy_auth.py").write_text("def login(user):\n    return old_check(user)\n")

    node_modules = tmp_path / "node_modules" / "somepkg"
    node_modules.mkdir(parents=True)
    (node_modules / "index.js").write_text("module.exports = {};\n")

    ssh_dir = tmp_path / ".ssh"
    ssh_dir.mkdir()
    (ssh_dir / "id_rsa").write_text("not-a-real-key")

    return tmp_path


@pytest.fixture
def allow_list(sample_project):
    return AllowList.from_paths([str(sample_project)])


def test_get_project_tree_includes_source_excludes_ignored(sample_project, allow_list):
    tree = get_project_tree(str(sample_project), allow_list)
    assert "auth_service.py" in tree
    assert "legacy_auth.py" in tree
    assert "pyproject.toml" in tree
    assert "node_modules" not in tree
    assert ".env" not in tree
    assert ".ssh" not in tree


def test_project_summary_finds_manifest_and_readme(sample_project, allow_list):
    summary = project_summary(str(sample_project), allow_list)
    assert "pyproject.toml" in summary
    assert "Demo" in summary


def test_read_file_returns_content(sample_project, allow_list):
    content = read_file(str(sample_project / "src" / "auth_service.py"), allow_list)
    assert "check_password" in content


def test_read_file_refuses_env_file(sample_project, allow_list):
    with pytest.raises(SafetyError):
        read_file(str(sample_project / ".env"), allow_list)


def test_read_file_redacts_secret_if_somehow_read(sample_project, allow_list, tmp_path):
    # A non-blocked file that happens to contain a secret-shaped string
    # should still have it redacted — defense in depth.
    leaky = sample_project / "src" / "notes.py"
    leaky.write_text("# leaked key: AQ.supersecretvalue1234567890\n")
    content = read_file(str(leaky), allow_list)
    assert "supersecretvalue" not in content
    assert "[REDACTED]" in content


def test_read_file_refuses_outside_allow_list(sample_project, allow_list, tmp_path):
    outside = tmp_path.parent / "outside.txt"
    with pytest.raises(SafetyError):
        read_file(str(outside), allow_list)


def test_read_file_refuses_ssh_dir(sample_project, allow_list):
    with pytest.raises(SafetyError):
        read_file(str(sample_project / ".ssh" / "id_rsa"), allow_list)


def test_search_files_finds_both_auth_services(sample_project, allow_list):
    results = search_files("login", str(sample_project), allow_list)
    paths = {r["path"] for r in results}
    assert "src/auth_service.py" in paths
    assert "src/legacy_auth.py" in paths


def test_search_files_skips_node_modules(sample_project, allow_list):
    results = search_files("exports", str(sample_project), allow_list)
    assert not any("node_modules" in r["path"] for r in results)


def test_build_context_tools_returns_four_bound_callables(allow_list):
    tools = build_context_tools(allow_list)
    assert len(tools) == 4
    names = {t.__name__ for t in tools}
    assert names == {
        "get_project_tree_tool",
        "project_summary_tool",
        "search_files_tool",
        "read_file_tool",
    }
    for tool in tools:
        assert tool.__doc__


def test_build_context_tools_tree_tool_works(sample_project, allow_list):
    tools = build_context_tools(allow_list)
    tree_tool = next(t for t in tools if t.__name__ == "get_project_tree_tool")
    tree = tree_tool(str(sample_project))
    assert "auth_service.py" in tree
