"""Bash command execution -- the second connector here (after
computer_use) that isn't purely read-only. Two tiers, not one:

1. A short, explicit ALLOWLIST of known-read-only commands (ls, cat, git
   status/log/diff, grep, find, pytest, ruff check, ...), plus `open`/
   `open -a <App> <path>` (launching an app/folder isn't a read, but it's
   not destructive either -- it doesn't delete or modify anything, which
   is the actual line the user drew when asking for this), runs
   immediately, no confirmation -- safe to hand to context_gatherer/
   clarifier/reprompter/executor alike, same as every other read-only
   connector in this project.
2. Everything else goes through ADK's own built-in ExecuteBashTool
   (google.adk.tools.bash_tool), used as-is. Its confirmation gate is
   hardcoded inside the tool itself, not a config flag this project could
   turn off -- every command through this tier asks the user to approve
   it first, with no attempt at a "blocklist of destructive commands"
   instead: such a blocklist can never be proven exhaustive (there's
   always some destructive command not yet enumerated -- rm, mv, sed -i,
   git push/reset --hard, package installs, dd, ...), while an allowlist
   of known-safe reads is actually auditable. This tier is executor-only,
   same as computer_use -- the other three agents' charter is staying
   read-only/non-confirming.
"""

from __future__ import annotations

import shlex
import subprocess
from collections.abc import Callable
from pathlib import Path

from google.adk.tools.bash_tool import BashToolPolicy, ExecuteBashTool

from voice_prompter.tools.safety import AllowList

# Whole-token prefix match, same scheme ExecuteBashTool itself uses for
# its own allowed_command_prefixes -- "git status" doesn't accidentally
# permit "git stash", and "ls" doesn't permit "lsof". Deliberately
# excludes anything that reaches the network (curl, wget, ping, ...) --
# "read-only locally" isn't the same guarantee as "side-effect-free", and
# the confirmed tier below is the right place for those.
#
# "open" is the one entry here that isn't a read: macOS's `open` just
# hands a path/app/URL off to LaunchServices and returns immediately --
# it doesn't delete or modify anything, which is the actual boundary the
# user asked for ("anything except deleting or updating contents"), not
# "read-only" specifically. It's intentionally NOT restricted to a fixed
# app allowlist (`open -a <anything>` matches) -- narrower than that adds
# a list to maintain for marginal benefit, since opening an app is the
# same action a user takes by double-clicking it themselves.
_SAFE_NO_CONFIRMATION_PREFIXES = (
    "ls",
    "cat",
    "pwd",
    "find",
    "grep",
    "rg",
    "head",
    "tail",
    "wc",
    "du",
    "df",
    "file",
    "which",
    "whoami",
    "date",
    "env",
    "uname",
    "open",
    "mdfind",
    "git status",
    "git log",
    "git diff",
    "git show",
    "git branch",
    "git remote -v",
    "git rev-parse",
    "pytest",
    "python -m pytest",
    "uv run pytest",
    "npm test",
    "npm run test",
    "go test",
    "ruff check",
    "ruff format --check",
)

_SAFE_COMMAND_TIMEOUT_SECONDS = 20
_MAX_OUTPUT_CHARS = 10_000


def _matches_safe_prefix(
    command: str, prefixes: tuple[str, ...] = _SAFE_NO_CONFIRMATION_PREFIXES
) -> bool:
    try:
        argv = shlex.split(command.strip())
    except ValueError:
        return False
    if not argv:
        return False
    for prefix in prefixes:
        prefix_argv = shlex.split(prefix)
        if argv[: len(prefix_argv)] == prefix_argv:
            return True
    return False


def build_safe_bash_tools(allow_list: AllowList, *, include_open: bool = True) -> list[Callable]:
    """The no-confirmation tier, bound to `allow_list`.

    include_open=False (used for the SHARED instance pipeline.py hands to
    context_gatherer/clarifier/reprompter) drops "open"/"open -a"/"open
    -R" from the safe list for this instance. Live-verified bug: those
    three stages are supposed to be read-only/context-gathering only,
    but "open" was never actually a read -- it's a real, user-visible
    action (launching an app) -- so context_gatherer could, and did,
    silently pre-empt the user's actual request ("open ChatGPT") itself
    while just "gathering context," before the executor -- the one stage
    whose whole job is taking the action and reporting it correctly --
    ever got a chance to run. The user saw a real action happen but
    still heard the generic "copied your prompt to the clipboard" line,
    because the ACTION attribution logic (runner.py's
    final_text_source) only ever considers the executor, which never
    got the chance to act at all here. The executor's own, separate
    build_safe_bash_tools call (inside build_executor) keeps
    include_open=True unchanged -- opening apps is squarely its job, and
    it's the stage that correctly reports on having done so.
    """
    safe_prefixes = (
        _SAFE_NO_CONFIRMATION_PREFIXES
        if include_open
        else tuple(p for p in _SAFE_NO_CONFIRMATION_PREFIXES if p != "open")
    )

    def run_safe_bash_tool(command: str, root: str) -> dict:
        root_path = allow_list.check(Path(root))
        if not _matches_safe_prefix(command, safe_prefixes):
            return {
                "error": (
                    f"{command!r} isn't on the auto-run safe list"
                    + (" (reads, plus open/open -a)" if include_open else " (reads only)")
                    + ". Use the executor's confirmed bash "
                    "tool for anything else -- it will ask the user to approve it "
                    "first."
                )
            }
        try:
            result = subprocess.run(
                shlex.split(command),
                cwd=root_path,
                capture_output=True,
                text=True,
                timeout=_SAFE_COMMAND_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return {"error": f"Command timed out after {_SAFE_COMMAND_TIMEOUT_SECONDS}s."}
        except OSError as exc:
            return {"error": f"Failed to run command: {exc}"}
        return {
            "stdout": result.stdout[:_MAX_OUTPUT_CHARS],
            "stderr": result.stderr[:_MAX_OUTPUT_CHARS],
            "returncode": result.returncode,
        }

    # Built after the function, not as a plain docstring literal, since
    # it must accurately reflect include_open for THIS instance -- a
    # model-facing lie here ("you can open things" when this instance
    # can't, or vice versa) is exactly the kind of mismatch that caused
    # the bug this parameter exists to fix.
    run_safe_bash_tool.__doc__ = (
        "Runs a known-safe bash command immediately, with no confirmation "
        "needed: reads (ls, cat, pwd, find, grep, head/tail, wc, du, df, "
        "file, which, whoami, date, env, uname, git status/log/diff/show/"
        "branch/remote -v/rev-parse, pytest, npm test, go test, ruff "
        "check/format --check)"
        + (
            ", plus `open`/`open -a <App> <path>` to launch an app or "
            "folder (not a read, but not destructive either)."
            if include_open
            else ". Does NOT include `open` -- opening/launching "
            "something is a real action, not context-gathering, and "
            "isn't yours to take: a later stage handles any action the "
            "request actually needs, automatically, after you're done."
        )
        + " Refuses anything not on this list -- for anything else "
        "(including anything that writes, deletes, or installs) this "
        "needs the executor's confirmed bash tool instead, which will "
        "ask the user to approve it first.\n\n"
        "Args:\n"
        "    command: The bash command to run.\n"
        "    root: Absolute path of the directory to run it in -- must "
        "be one of the allowed project roots."
    )

    return [run_safe_bash_tool]


def build_confirmed_bash_tool(allow_list: AllowList) -> ExecuteBashTool:
    """The confirm-everything tier -- ADK's own ExecuteBashTool, workspace
    pinned to the first allowed root (the project context_gatherer et al.
    already treat as the default). No allowed_command_prefixes
    restriction: this is the path through which anything NOT on the safe
    list runs, by design -- the confirmation itself is the safety control
    here, not a command allowlist."""
    return ExecuteBashTool(workspace=allow_list.roots[0], policy=BashToolPolicy())
