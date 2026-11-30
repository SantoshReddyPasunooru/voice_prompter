from __future__ import annotations

import io
import json
import urllib.error

import pytest

from voice_prompter.tools import github as gh
from voice_prompter.tools.safety import AllowList


@pytest.fixture
def allow_list(tmp_path):
    return AllowList.from_paths([str(tmp_path)])


def _make_git_repo(tmp_path, remote_url: str):
    git_dir = tmp_path / ".git"
    git_dir.mkdir()
    (git_dir / "config").write_text(
        f'[remote "origin"]\n\turl = {remote_url}\n\tfetch = +refs/heads/*:refs/remotes/origin/*\n'
    )


def test_detect_repo_slug_parses_https_remote(tmp_path):
    _make_git_repo(tmp_path, "https://github.com/santoshreddypasunooru/voice_prompter.git")
    assert gh._detect_repo_slug(tmp_path) == ("santoshreddypasunooru", "voice_prompter")


def test_detect_repo_slug_parses_ssh_remote(tmp_path):
    _make_git_repo(tmp_path, "git@github.com:santoshreddypasunooru/voice_prompter.git")
    assert gh._detect_repo_slug(tmp_path) == ("santoshreddypasunooru", "voice_prompter")


def test_detect_repo_slug_raises_without_git_dir(tmp_path):
    with pytest.raises(gh.GitHubError, match="No .git directory"):
        gh._detect_repo_slug(tmp_path)


def test_detect_repo_slug_raises_without_github_remote(tmp_path):
    _make_git_repo(tmp_path, "https://gitlab.com/someone/somewhere.git")
    with pytest.raises(gh.GitHubError, match="No GitHub remote"):
        gh._detect_repo_slug(tmp_path)


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_ISSUE = {
    "number": 1,
    "title": "Fix the thing",
    "html_url": "https://github.com/o/r/issues/1",
    "user": {"login": "alice"},
    "labels": [{"name": "bug"}],
    "created_at": "2026-01-01T00:00:00Z",
}
_PR = {
    "number": 2,
    "title": "Add the feature",
    "html_url": "https://github.com/o/r/pull/2",
    "user": {"login": "bob"},
    "labels": [],
    "created_at": "2026-01-02T00:00:00Z",
    "pull_request": {"url": "https://api.github.com/repos/o/r/pulls/2"},
}


def test_list_open_issues_and_prs_distinguishes_issues_from_prs(tmp_path, allow_list, monkeypatch):
    _make_git_repo(tmp_path, "https://github.com/o/r.git")
    body = json.dumps([_ISSUE, _PR]).encode()
    monkeypatch.setattr(gh.urllib.request, "urlopen", lambda *a, **k: _FakeResponse(body))

    results = gh.list_open_issues_and_prs(str(tmp_path), allow_list)

    assert results == [
        {
            "number": 1,
            "title": "Fix the thing",
            "url": "https://github.com/o/r/issues/1",
            "type": "issue",
            "author": "alice",
            "labels": ["bug"],
            "created_at": "2026-01-01T00:00:00Z",
        },
        {
            "number": 2,
            "title": "Add the feature",
            "url": "https://github.com/o/r/pull/2",
            "type": "pull_request",
            "author": "bob",
            "labels": [],
            "created_at": "2026-01-02T00:00:00Z",
        },
    ]


def test_list_open_issues_and_prs_sends_bearer_token_when_given(tmp_path, allow_list, monkeypatch):
    _make_git_repo(tmp_path, "https://github.com/o/r.git")
    seen_requests = []

    def fake_urlopen(request, timeout=None):
        seen_requests.append(request)
        return _FakeResponse(b"[]")

    monkeypatch.setattr(gh.urllib.request, "urlopen", fake_urlopen)

    gh.list_open_issues_and_prs(str(tmp_path), allow_list, token="secret-token")

    assert seen_requests[0].get_header("Authorization") == "Bearer secret-token"


def test_list_open_issues_and_prs_omits_auth_header_without_token(
    tmp_path, allow_list, monkeypatch
):
    _make_git_repo(tmp_path, "https://github.com/o/r.git")
    seen_requests = []

    def fake_urlopen(request, timeout=None):
        seen_requests.append(request)
        return _FakeResponse(b"[]")

    monkeypatch.setattr(gh.urllib.request, "urlopen", fake_urlopen)

    gh.list_open_issues_and_prs(str(tmp_path), allow_list)

    assert seen_requests[0].get_header("Authorization") is None


def test_list_open_issues_and_prs_raises_on_404(tmp_path, allow_list, monkeypatch):
    _make_git_repo(tmp_path, "https://github.com/o/r.git")

    def _raise(*a, **k):
        body = json.dumps({"message": "Not Found"}).encode()
        raise urllib.error.HTTPError("url", 404, "Not Found", {}, io.BytesIO(body))

    monkeypatch.setattr(gh.urllib.request, "urlopen", _raise)

    with pytest.raises(gh.GitHubError, match="not found"):
        gh.list_open_issues_and_prs(str(tmp_path), allow_list)


def test_list_open_issues_and_prs_raises_on_403(tmp_path, allow_list, monkeypatch):
    _make_git_repo(tmp_path, "https://github.com/o/r.git")

    def _raise(*a, **k):
        body = json.dumps({"message": "API rate limit exceeded"}).encode()
        raise urllib.error.HTTPError("url", 403, "Forbidden", {}, io.BytesIO(body))

    monkeypatch.setattr(gh.urllib.request, "urlopen", _raise)

    with pytest.raises(gh.GitHubError, match="rate limit"):
        gh.list_open_issues_and_prs(str(tmp_path), allow_list)


def test_list_open_issues_and_prs_wraps_connection_error(tmp_path, allow_list, monkeypatch):
    _make_git_repo(tmp_path, "https://github.com/o/r.git")

    def _raise(*a, **k):
        raise urllib.error.URLError("no connection")

    monkeypatch.setattr(gh.urllib.request, "urlopen", _raise)

    with pytest.raises(gh.GitHubError, match="Could not reach"):
        gh.list_open_issues_and_prs(str(tmp_path), allow_list)


def test_build_github_tools_returns_one_tool(allow_list):
    tools = gh.build_github_tools(allow_list)
    names = {t.__name__ for t in tools}
    assert names == {"list_github_issues_and_prs_tool"}


def test_github_tool_reads_token_from_environment_at_call_time(tmp_path, allow_list, monkeypatch):
    # Not baked in at build time -- a token set (or changed) after
    # build_github_tools() is called should still be picked up.
    _make_git_repo(tmp_path, "https://github.com/o/r.git")
    seen_requests = []

    def fake_urlopen(request, timeout=None):
        seen_requests.append(request)
        return _FakeResponse(b"[]")

    monkeypatch.setattr(gh.urllib.request, "urlopen", fake_urlopen)
    (tool,) = gh.build_github_tools(allow_list)

    monkeypatch.setenv("GITHUB_TOKEN", "late-token")
    tool(str(tmp_path))

    assert seen_requests[0].get_header("Authorization") == "Bearer late-token"
