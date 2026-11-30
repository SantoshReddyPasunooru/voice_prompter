"""Lists open issues and pull requests for a project's GitHub repo.

Read-only, like every other context tool. The repo is identified from the
project's own `.git/config` (the `origin` remote), not something the model
has to guess or ask the user for — same "don't make the model request
information you can just go get" philosophy as fs_tools.py and
browser_tabs.py.

GITHUB_TOKEN (optional) raises the rate limit and allows reading private
repos; without it, this still works for any public repo, just capped at
GitHub's unauthenticated 60-requests/hour limit. Read directly from the
environment here, not threaded through Settings, since it's a credential
like GOOGLE_API_KEY, not a behavior toggle.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from voice_prompter.tools.safety import AllowList

API_BASE = "https://api.github.com"
_TIMEOUT = 10
MAX_ITEMS = 30

# Matches both the SSH form (git@github.com:owner/repo.git) and the HTTPS
# form (https://github.com/owner/repo(.git)?) in one pattern, since
# `origin` could legitimately be configured either way.
_REMOTE_PATTERN = re.compile(r"github\.com[:/]+([^/]+)/([^/.]+)(?:\.git)?")


class GitHubError(Exception):
    """Raised when the repo can't be identified, or the GitHub API call fails."""


def _detect_repo_slug(root_path: Path) -> tuple[str, str]:
    git_config = root_path / ".git" / "config"
    if not git_config.is_file():
        raise GitHubError(f"No .git directory found at {root_path} — not a git repo root?")

    config_text = git_config.read_text(errors="ignore")
    match = _REMOTE_PATTERN.search(config_text)
    if not match:
        raise GitHubError(f"No GitHub remote found in {git_config}.")
    owner, repo = match.group(1), match.group(2)
    return owner, repo


def list_open_issues_and_prs(
    root: str, allow_list: AllowList, *, token: str | None = None
) -> list[dict]:
    """Open issues and PRs for the repo at `root`, newest first."""
    root_path = allow_list.check(Path(root))
    owner, repo = _detect_repo_slug(root_path)

    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "voice_prompter",  # GitHub's API 403s with no User-Agent at all
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    url = f"{API_BASE}/repos/{owner}/{repo}/issues?state=open&per_page={MAX_ITEMS}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=_TIMEOUT) as response:  # noqa: S310
            raw = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        body = exc.read().decode(errors="ignore")
        message = json.loads(body).get("message", body) if body else str(exc)
        if exc.code == 404:
            raise GitHubError(f"{owner}/{repo} not found (private repo and no token?).") from exc
        if exc.code == 403:
            raise GitHubError(f"GitHub API rate-limited or forbidden: {message}") from exc
        raise GitHubError(f"GitHub API error {exc.code}: {message}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise GitHubError(f"Could not reach GitHub API: {exc}") from exc

    # The /issues endpoint returns both issues and PRs -- a "pull_request"
    # key's *presence* (not its value) is GitHub's own way of telling them
    # apart, there's no separate boolean field for it.
    return [
        {
            "number": item["number"],
            "title": item["title"],
            "url": item["html_url"],
            "type": "pull_request" if "pull_request" in item else "issue",
            "author": item["user"]["login"],
            "labels": [label["name"] for label in item.get("labels", [])],
            "created_at": item["created_at"],
        }
        for item in raw
    ]


def build_github_tools(allow_list: AllowList) -> list[Callable]:
    """Model-facing tools, bound to `allow_list`. Reads GITHUB_TOKEN itself
    at call time (not baked in at build time) so a token set after the
    process starts is still picked up."""

    def list_github_issues_and_prs_tool(root: str) -> list[dict]:
        """Lists open issues and pull requests for the project at `root`'s
        GitHub repo (detected from its .git/config, not something you need
        to ask the user for). Use this when the request references "the
        open issues", "my PRs", or similar — not for every request.

        Args:
            root: Absolute path to the project directory (must be a git
                repo with a GitHub `origin` remote).
        """
        return list_open_issues_and_prs(root, allow_list, token=os.environ.get("GITHUB_TOKEN"))

    return [list_github_issues_and_prs_tool]
