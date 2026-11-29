import pytest

from voice_prompter.context.overview import build_overview
from voice_prompter.tools.safety import AllowList


@pytest.fixture
def allow_list(tmp_path):
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\n')
    (tmp_path / "README.md").write_text("# Demo\n")
    return AllowList.from_paths([str(tmp_path)])


def test_build_overview_has_tree_and_summary(tmp_path, allow_list):
    overview = build_overview(str(tmp_path), allow_list)
    assert overview.root == str(tmp_path)
    assert tmp_path.name in overview.tree
    assert "pyproject.toml" in overview.summary


def test_overview_render_contains_both(tmp_path, allow_list):
    overview = build_overview(str(tmp_path), allow_list)
    rendered = overview.render()
    assert "Tree:" in rendered
    assert overview.tree in rendered
    assert overview.summary in rendered
