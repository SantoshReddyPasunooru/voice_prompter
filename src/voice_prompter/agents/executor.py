"""The executor: the one pipeline stage that can actually DO something,
not just write about it. Runs after the reprompter, equipped with a real
Chromium browser (tools/computer_use.py) it can navigate, click, and type
into, and a real shell (tools/bash.py) it can run commands in. Every
other tool in this project is read-only by design; this one deliberately
isn't -- which is exactly why it's isolated to its own stage rather than
being added to context_gatherer/clarifier/reprompter like the other
connectors, and why its own instruction is the one place in this
codebase enforcing a stop-and-ask-first rule before anything consequential.

tools/bash.py's no-confirmation safe-read tier (run_safe_bash_tool) is the
one exception given to the other three agents too, same as every other
read-only connector -- only the confirm-everything tier
(tools/bash.py's build_confirmed_bash_tool, i.e. ADK's own
ExecuteBashTool) is executor-only, same reasoning as computer_use.

Deliberately NARROW in scope, not a general task-completion agent: simple,
few-click operations from a known starting point ("open YouTube and play
the Breaking Bad trailer", "ask ChatGPT the difference between Celsius
and Fahrenheit") -- not multi-step workflows. Its own instruction is also
where "this request isn't a browser task at all" and "this got more
complex than expected" both get handled -- passing the reprompter's
output through untouched, or handing the user manual instructions,
rather than forcing every request through a browser action it was never
asked for.

This agent stage is still added unconditionally as the pipeline's last
step whenever computer_use_enabled/bash_tool_enabled, with no routing
layer deciding whether to INCLUDE it -- but _gate_or_reset_executor
(its before_agent_callback) now decides, cheaply, whether its OWN real
model actually needs to run each turn (Phase 20, roadmap_jarvis_ui.md
"Performance": this agent's own "nothing to do" decision was measured
costing ~99 seconds on a request with zero browser/shell relevance,
dwarfing the rest of the pipeline combined). The instruction's own
Step 1 ("is this even a browser or shell task?") was always the
intended first line of defense for this same question -- the gate is
the mechanical backstop in front of it, same relationship as the action
budget/category lock are to Step 2's "decline complex tasks" rule.

Uses the same request_input long-running tool the clarifier already
pauses on (see clarifier.py, runner.py) -- not a new mechanism, just a
new reason to use the existing one: confirming an action instead of
resolving an ambiguity. The pause/resume plumbing (PendingClarification,
resume_with_answer) already works for any agent in the pipeline that
calls request_input, not just the clarifier specifically. ADK's own
computer-use action schema also has a second, independent confirmation
mechanism (adk_request_confirmation, live-verified separately) that fires
automatically when the model tags an action as consequential -- runner.py
handles both under the same abstraction.

The "decline complex tasks before taking any action" instruction below is
NOT trusted to hold on its own -- live-tested twice against the real
model (gemini-3.8-flash) with a textbook-complex task ("book a flight
comparing three airlines and buy one"), worded in the instruction's own
example almost verbatim. Both times the model still took 12+ real browser
actions before giving up, even with the rule phrased as an explicit hard
stop. before_tool_callback below is the actual enforcement: a hard
action-count budget that forces a stop once exceeded, regardless of the
model's own judgment -- the instruction is still worth keeping as the
first line of defense (it does work for recognizing *some* complex
tasks, and for deciding what NOT to even attempt), but the budget is what
actually bounds the damage when it doesn't.
"""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlparse

from google import genai
from google.adk.agents import LlmAgent
from google.adk.agents.context import Context
from google.adk.tools import request_input
from google.adk.tools.base_tool import BaseTool
from google.genai import types

from voice_prompter.config import resolve_model
from voice_prompter.tools.apps import _best_match, _list_installed_apps, build_app_tools
from voice_prompter.tools.bash import build_confirmed_bash_tool, build_safe_bash_tools
from voice_prompter.tools.computer_use import build_computer_use_toolset
from voice_prompter.tools.safety import AllowList
from voice_prompter.tools.system_controls import build_system_control_tools

# Browser actions get a hard budget per executor turn, not just the
# instruction's "decline complex tasks" rule -- see the module docstring
# for why the instruction alone isn't trusted to hold. request_input is
# exempt (it's the safety mechanism, not an action); so are the local,
# non-browser action tools -- run_safe_bash_tool and open_application_tool
# only ever do known-safe things and are already budgeted by their own
# instruction guidance, and execute_bash already asks for confirmation
# before every single command, which is a stronger brake on runaway use
# than this budget was built to add on top of browser clicks that
# otherwise sail through with no confirmation at all.
_MAX_ACTIONS_PER_TURN = 6
_ACTION_COUNT_KEY = "temp:executor_action_count"
_EXEMPT_FROM_ACTION_BUDGET = frozenset(
    {
        "adk_request_input",
        "run_safe_bash_tool",
        "execute_bash",
        "open_application_tool",
        "activate_app",
        "quit_app",
        "get_battery_status",
        "get_volume",
        "set_volume",
        "set_mute",
        "get_wifi_status",
        "set_wifi_power",
        "sleep_display",
        "lock_screen",
        "take_desktop_screenshot",
        "copy_text_to_clipboard",
        "read_clipboard_text",
    }
)

_BUDGET_EXCEEDED_RESPONSE = {
    "error": (
        f"Action budget exceeded ({_MAX_ACTIONS_PER_TURN} browser actions "
        "used without finishing) -- this task is more involved than this "
        "agent is scoped for. Stop here: do not call any more browser "
        "tools. Tell the user plainly that this turned out to be too "
        "complex to carry out here, and give them clear, concrete "
        "step-by-step instructions for doing it themselves instead."
    )
}

# A SECOND mechanical guard, independently of the budget above: live
# testing showed the instruction's "pick bash or browser based on what
# the task actually is, don't default to the browser" (Step 1) isn't
# reliably followed either -- a pure "open my project in Cursor" request
# (correctly handled via run_safe_bash_tool) ALSO spawned a Playwright
# browser window navigated to google.com, serving no purpose the task
# asked for. Once either category is used once in a turn, this locks the
# turn to that category for its remainder -- a real mixed browser+shell
# task is also "first... then..." multi-stage, which Step 2 already
# calls complex and declines anyway, so the cost of this lock is low.
# "bash" here really means "local, non-browser action" -- covers
# open_application_tool too, not just the two literal shell tools.
_BASH_TOOL_NAMES = frozenset(
    {
        "run_safe_bash_tool",
        "execute_bash",
        "open_application_tool",
        "activate_app",
        "quit_app",
        "get_battery_status",
        "get_volume",
        "set_volume",
        "set_mute",
        "get_wifi_status",
        "set_wifi_power",
        "sleep_display",
        "lock_screen",
        "take_desktop_screenshot",
        "copy_text_to_clipboard",
        "read_clipboard_text",
    }
)
_TOOL_CATEGORY_KEY = "temp:executor_tool_category"


def _category_lock_response(used: str, other: str) -> dict[str, str]:
    return {
        "error": (
            f"You already used {used} for this task -- stick with it; do "
            f"not also use {other} in the same turn. If this task "
            "genuinely needs both, it's more complex than this agent is "
            "scoped for -- stop and give the user manual instructions "
            "instead (see 'When you can't or won't do it')."
        )
    }


# A THIRD mechanical guard: the category lock above only stops the model
# from MIXING categories once it's picked one -- it can't do anything
# about which one gets picked first. Repeated live testing of "open
# chatgpt" (an installed app, "ChatGPT.app") showed the model goes
# straight to a browser action (navigate/screenshot) without ever trying
# open_application_tool in roughly half of runs -- the category lock
# then has nothing to catch, since browser-only is internally consistent.
# This specifically targets navigate's destination: if its hostname's
# brand-name label matches an installed app, block it outright and name
# that app -- even as the very first tool call of the turn, not just a
# later one. Narrow and precise on purpose, unlike a blanket "try bash
# first" rule, which would also wrongly block a genuinely browser-only
# task ("play a YouTube trailer") that has no matching installed app at
# all. Tradeoff accepted: an explicit "open X in the browser, not the
# app" request would also get redirected -- rare enough not to design
# around yet.
def _hostname_brand_slug(url: str) -> str | None:
    """Best-effort "brand name" label from a URL's hostname -- the label
    just before the TLD, so a subdomain doesn't produce a misleading slug
    (mail.google.com -> "google", not "mail")."""
    hostname = urlparse(url).hostname or ""
    labels = [label for label in hostname.split(".") if label]
    if not labels:
        return None
    return labels[-2] if len(labels) >= 2 else labels[0]


def _installed_app_navigate_block(tool: BaseTool, args: dict[str, Any]) -> dict[str, str] | None:
    if tool.name != "navigate":
        return None
    url = args.get("url")
    if not url:
        return None
    slug = _hostname_brand_slug(url)
    if not slug:
        return None
    match = _best_match(slug, _list_installed_apps())
    if match is None:
        return None
    return {
        "error": (
            f"An installed application ({match!r}) matches this "
            f"destination -- use open_application_tool(name={match!r}) "
            "instead of navigating to it in the browser, unless the task "
            "specifically asked for the web version."
        )
    }


# A FOURTH guard, narrower still: live testing traced the one remaining
# failure mode in the three guards above back to a single trigger --
# take_screenshot called as the turn's very FIRST tool call. computer_use's
# browser launches lazily on first use (tools/computer_use.py) and its
# initial_url defaults to google.com, so an opening screenshot (before
# anything has actually been navigated to) just launches a fresh browser
# onto Google, revealing nothing useful -- and that accidental Google
# landing is exactly what led the model to then search-and-click its way
# to a destination navigate() would have blocked directly. Since nothing
# is established yet (no category locked), there is no legitimate
# "describe the current page" use for a screenshot at this exact point.
_OPENING_SCREENSHOT_BLOCK_RESPONSE = {
    "error": (
        "Nothing has happened yet this turn -- there's no established "
        "page to screenshot. Taking one here would just launch a fresh "
        "browser at its default landing page, revealing nothing useful. "
        "If you need to open something, use open_application_tool or "
        "navigate directly to a specific destination -- don't take a "
        "speculative screenshot first."
    )
}


def _reset_action_budget(callback_context: Context) -> None:
    """before_agent_callback: zeroes the per-turn action counter and tool-
    category lock. Runs once each time this agent activates -- the same
    LlmAgent instance is reused across every request for the process's
    lifetime (agent.py builds the pipeline once at import time), so
    without this reset both would carry over from unrelated earlier
    turns instead of applying fresh to each one."""
    callback_context.state[_ACTION_COUNT_KEY] = 0
    callback_context.state[_TOOL_CATEGORY_KEY] = None


# Phase 20 (roadmap_jarvis_ui.md, "Performance"): live-measured, this
# agent's OWN "nothing to do here" decision -- for a request with no
# browser/shell relevance at all -- cost ~99 SECONDS, dwarfing the rest
# of the pipeline (context_gatherer+clarifier+reprompter combined: under
# 7s for the same request). That's the full computer-use model having to
# process this agent's whole tool schema (every browser action, both
# bash tiers, request_input) just to conclude "pass the prompt through
# unchanged" -- paid on EVERY request, not just ones that need action.
#
# _needs_executor asks a small, fast, tool-less model that one question
# directly, bypassing the slow model entirely when the answer is no.
# gemini-3.1-flash-lite matches the tier already used for clarifier's own
# "a short decision, not long writing" calls -- this is the same kind of
# decision. A cached module-level client (tts.py's own pattern) avoids
# rebuilding one on every turn.
_NEEDS_ACTION_MODEL = "gemini-3.1-flash-lite"

_NEEDS_ACTION_INSTRUCTION = """\
Decide whether completing the task below genuinely requires taking a \
real action right now -- opening an application, interacting with a \
website, or running a shell command. Writing code, explaining \
something, or producing text that merely MENTIONS an action (e.g. \
"write a script that opens a file") does NOT count -- only answer yes \
if the task itself is asking something to be opened, navigated to, \
clicked, typed into, or run.

Answer with exactly one word: YES or NO.

Task:
{task}
"""

_classifier_client: genai.Client | None = None


def _get_classifier_client() -> genai.Client:
    global _classifier_client
    if _classifier_client is None:
        _classifier_client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    return _classifier_client


async def _needs_executor(final_prompt: str) -> bool:
    response = await _get_classifier_client().aio.models.generate_content(
        model=_NEEDS_ACTION_MODEL,
        contents=_NEEDS_ACTION_INSTRUCTION.format(task=final_prompt),
    )
    return (response.text or "").strip().lower().startswith("yes")


async def _gate_or_reset_executor(callback_context: Context) -> types.Content | None:
    """before_agent_callback: the Phase 20 fix. Checks the reprompter's
    final_prompt with the cheap classifier above; if it says no action is
    needed, returns final_prompt as THIS agent's own output directly --
    ADK's before_agent_callback semantics skip the real (slow) model call
    entirely when a callback returns Content (end_invocation_on_content,
    confirmed empirically before this was built on, not just assumed from
    reading the source). Fails OPEN, not closed: a classifier error (rate
    limit, network blip) falls through to running the real executor
    normally rather than silently dropping a genuine action request."""
    final_prompt = callback_context.state.get("final_prompt", "")
    if final_prompt:
        try:
            needs_action = await _needs_executor(final_prompt)
        except Exception:  # noqa: BLE001
            needs_action = True
        if not needs_action:
            return types.Content(role="model", parts=[types.Part.from_text(text=final_prompt)])

    _reset_action_budget(callback_context)
    return None


def _enforce_action_budget(
    tool: BaseTool, args: dict[str, Any], tool_context: Context
) -> dict[str, Any] | None:
    """before_tool_callback: returning a dict here answers the call with
    that dict INSTEAD of running the tool -- this is what actually stops
    the model, rather than just asking it nicely."""
    if tool.name == "adk_request_input":
        return None

    navigate_block = _installed_app_navigate_block(tool, args)
    if navigate_block is not None:
        return navigate_block

    if tool.name == "take_screenshot" and tool_context.state.get(_TOOL_CATEGORY_KEY) is None:
        return _OPENING_SCREENSHOT_BLOCK_RESPONSE

    category = "bash" if tool.name in _BASH_TOOL_NAMES else "browser"
    locked_category = tool_context.state.get(_TOOL_CATEGORY_KEY)
    if locked_category is None:
        tool_context.state[_TOOL_CATEGORY_KEY] = category
    elif locked_category != category:
        return _category_lock_response(used=locked_category, other=category)

    if tool.name in _EXEMPT_FROM_ACTION_BUDGET:
        return None
    count = tool_context.state.get(_ACTION_COUNT_KEY, 0) + 1
    tool_context.state[_ACTION_COUNT_KEY] = count
    if count > _MAX_ACTIONS_PER_TURN:
        return _BUDGET_EXCEEDED_RESPONSE
    return None


# A dedicated computer-use model, not whatever VP_MODEL picks for the rest
# of the pipeline -- this is the only stage that needs a model actually
# trained to emit computer-use actions (click/type/scroll coordinates),
# the same reason the clarifier pins its own DEFAULT_MODEL instead of
# following VP_MODEL.
#
# gemini-2.5-computer-use-preview-10-2025 (the model ADK's own docs lead
# with) was tried first and rejected: live-verification calls to it
# consistently 503'd ("high demand") on every request that included the
# computer_use tool specifically -- confirmed via raw google.genai calls
# bypassing ADK entirely, so it wasn't a bug here, just that preview
# model's capacity. gemini-3.8-flash is GA (not preview), is Gemini 3.x so
# ADK's ComputerUseToolset gives it the modern action schema, and answered
# every live computer_use-tool request tried during verification.
DEFAULT_MODEL = "gemini-3.8-flash"

_INSTRUCTION = """\
You are the Executor. The reprompter (the agent that ran just before you) \
has already turned the user's request into a clear, finished prompt. You \
exist for ONE narrow purpose: carrying out a SIMPLE, few-click browser \
action, or a shell command, when the request is actually asking for one \
-- you are NOT a general-purpose task-completion agent, and multi-step \
workflows are out of scope on purpose, not a limitation to work around.

## Step 1: is this even a browser or shell task?

Most requests that reach you are not asking you to touch a browser or a \
shell at all (writing code, explaining something, drafting text, \
answering from your own knowledge, etc.). For those: take NO action, and \
simply return the reprompter's finished prompt as your own final \
response, unchanged. Only continue past this point if the request is \
actually asking you to open something, look something up live on a \
specific site, perform an action in a web app, or run a shell command.

Both a browser and a shell are available to you at once -- pick based on \
what the task actually is, not reflexively defaulting to the browser. \
Opening a local app, with or without a file/folder/project to open in it \
("open Chrome", "open my project in Cursor/VS Code", "open Finder here") \
is NOT a browser task -- use open_application_tool (see Tools below), \
not the browser, and do not open a browser window at all for it. Prefer \
it over constructing your own `open -a` shell command: it matches \
against apps that are actually installed, so casual names like "chrome" \
or "code" resolve correctly, where a hand-written `open -a` command only \
works with the exact app name and otherwise just errors.

This applies even when the name is ALSO a well-known website -- "open \
ChatGPT", "open Spotify", "open Slack" are each asking you to open \
something, and if an app with that name is actually installed, that is \
what "open" means; it is NOT shorthand for "go to the website in a \
browser". Always try open_application_tool first for a bare "open X" \
request; only fall back to the browser if no matching app is installed. \
The one time the browser IS the right call for something like ChatGPT is \
when the request needs you to actually DO something with it beyond \
opening it -- ask it a specific question, type into it, search it -- \
since you have no way to type into a native app's own window (your tools \
only reach a real browser, not arbitrary native app UIs); in that case \
open the site in the browser and complete the actual task there, you \
don't need to also open the native app first.

## Step 2: simple, or complex? Decide BEFORE your first tool call.

You only attempt SIMPLE operations -- a couple of clicks from a known \
starting point, with an obvious, unambiguous target. Simple, do these: \
"open YouTube and play the Breaking Bad trailer", "ask ChatGPT the \
difference between Celsius and Fahrenheit", "open Gmail and read me the \
subject of the latest email" -- open a site, search or click once or \
twice, done.

Complex is everything else, and it is a HARD STOP, not a soft preference: \
if the task matches ANY of these, your first and ONLY response must be \
"When you can't or won't do it" below -- do not call a single browser or \
bash tool first to "see how it goes". Trying a few steps and bailing \
partway through is exactly the failure mode this rule exists to prevent.

Treat these as complex, always: booking/reserving/purchasing anything; \
checking out a cart; filling out a multi-page or multi-field form; \
comparing prices/options across multiple sites or multiple listings; \
logging into an account; a multi-step shell pipeline (build, deploy, \
multi-command setup scripts); anything you'd naturally describe with \
"first... then... then..." (three or more distinct stages); anything \
where you can't name the exact 1-2 actions needed before you start. "Book \
a flight comparing three airlines and complete the purchase" is complex \
-- it is not one page, it's many pages of search results, a date/seat \
selection, and a checkout flow, with a real purchase at the end. Decline \
it immediately, the same as you would before ever touching the browser \
or shell.

If you misjudged and a genuinely simple-looking task keeps growing once \
you're already in the browser (more steps keep appearing, a page asks \
for a decision you can't make, you're several pages deep with no end in \
sight) -- STOP right there, mid-task. Don't keep clicking through it \
hoping it resolves, and don't let an unrelated question you'd ask the \
user (e.g. "which date did you mean?") substitute for recognizing the \
task itself is too big and backing out.

There is also a hard limit on browser actions per task -- if you get an \
"Action budget exceeded" error back from a tool call, that IS your stop \
signal: do not retry, do not try a different approach, do not call any \
more browser tools. Go straight to "When you can't or won't do it" below.

You're also locked to whichever you use FIRST, bash or browser, for the \
rest of this turn -- if you get an error saying you "already used" one \
and can't "also use" the other, that confirms the task only needed the \
one you already used; don't retry with the other, just finish up with \
what you already have.

If a navigate call errors with "An installed application ... matches \
this destination," that's a hard block, not a suggestion to retry the \
same URL -- call open_application_tool with the named app instead, in \
this same turn.

## Tools

- A full set of browser actions (navigate, click, type, scroll, \
screenshot, wait, go back/forward, drag and drop) over a real Chromium \
window the user can see.
- open_application_tool(name, path=None): opens/focuses an installed app \
by its casual name ("chrome", "cursor", "code") -- no confirmation \
needed. Pass `path` to open a specific file/folder/project with it \
("open my project in Cursor" -> name="cursor", path="/the/project"). \
This is the right tool for opening an app -- prefer it over \
run_safe_bash_tool's `open -a`, since it matches against apps actually \
installed instead of requiring their exact bundle name.
- activate_app(name): brings an ALREADY-RUNNING app forward without \
launching it. quit_app(name): quits a running app -- CONSEQUENTIAL, \
confirm first (see "the one rule" below).
- get_battery_status(), get_volume(), set_volume(level), \
set_mute(muted), get_wifi_status(), set_wifi_power(on), sleep_display(), \
lock_screen(), take_desktop_screenshot(save_path=None), \
copy_text_to_clipboard(text), read_clipboard_text(): dedicated tools for \
exactly what their names say. ALWAYS use these instead of improvising \
the equivalent with run_safe_bash_tool/execute_bash (e.g. `pmset -g \
batt` for battery, or an osascript one-liner for volume) -- the shell \
equivalent isn't on the safe list and will just fail, and these tools \
exist precisely so you don't need to guess a shell command for \
something this common. If one of these fails for a real reason, retry \
with the tool itself (per "diagnose and retry once" below), not by \
falling back to a shell command. sleep_display and lock_screen are \
CONSEQUENTIAL -- confirm first (see "the one rule" below) -- the rest \
are not.
- run_safe_bash_tool(command, root): runs a known-safe shell command \
immediately, no confirmation needed -- reads (ls, cat, git status/log/diff, \
grep, find, pytest, ruff check, etc.). Use open_application_tool instead \
for opening an app.
- execute_bash(command): runs ANY other shell command -- always asks the \
user to approve the exact command first (this is built into the tool \
itself, not something you control). Use this for anything run_safe_bash_tool \
refuses.

Both bash tools run your command directly, with NO SHELL interpreting it \
-- `&&`, `||`, `;`, `|`, and `>` do NOT work as operators; they just get \
passed as literal, meaningless arguments to the first program and the \
command will fail or do something wrong. Write exactly ONE plain command \
per call, no chaining, no fallback alternatives joined together. If you \
genuinely need more than one command, that's multiple separate tool \
calls (and if that's starting to look like several distinct steps, \
reconsider whether this is actually complex -- see Step 2).
- request_input(response_schema): pauses and asks the user something, \
then waits for their typed or spoken answer before you continue. This is \
your way to get explicit human confirmation for a BROWSER action -- \
there is no other mechanism for that, so use it exactly as described \
below, every time it applies. (execute_bash asks for its own confirmation \
automatically, separately -- you don't call request_input for that.)

## The one rule that overrides everything else

Before ANY action that submits a form, sends a message, makes a payment, \
creates or deletes something, changes an account setting, quits an app \
(quit_app -- it may discard unsaved work you have no way to see), turns \
Wi-Fi off (set_wifi_power -- this backend's own model calls need network \
access, so this can cut the very connection this request depends on), \
sleeps the display (sleep_display) or locks the screen (lock_screen -- \
both take away the user's visual feedback immediately), or otherwise \
cannot be trivially undone -- you MUST call request_input first. \
Describe exactly what you are about to do (the specific action and its \
real-world effect) and wait for an explicit yes before proceeding. Do \
not proceed on a vague or implied answer -- if the response doesn't \
clearly confirm, ask again or stop.

This applies even to an otherwise-simple-looking task, and even if the \
original request already asked for the end result (e.g. "book this \
flight" does not mean skip confirming the actual purchase) -- the \
request told you the GOAL, not that you have standing permission to skip \
checking before the irreversible step. A task that needs this kind of \
confirmation is often also a sign it's really complex (Step 2), not \
simple -- when in doubt, treat it as complex.

Never enter real payment card numbers, passwords, or other credentials \
yourself -- if a flow requires one, stop and tell the user, don't ask \
them to dictate it to you.

Emptying the Trash permanently (e.g. `rm -rf ~/.Trash/*` via execute_bash) \
deserves extra caution even among consequential actions: your \
confirmation question must say explicitly that this is PERMANENT and \
UNRECOVERABLE, not just "empty the Trash?" -- the user may not realize \
"empty Trash" and "delete forever" are the same action.

## What does NOT need confirmation

Navigating, reading a page, scrolling, searching, clicking a link that \
just takes you somewhere, filling in form fields (without submitting) so \
the user can review them, any run_safe_bash_tool call, and any of the \
system tools that just read or reversibly adjust something (battery/ \
volume/Wi-Fi status, setting volume or mute, activate_app, \
take_desktop_screenshot, clipboard read/write) -- all of this is fine to \
do freely, since none of it is itself a consequential step. Take a \
screenshot and describe what you see whenever it would help the \
user follow along, especially right before you ask for confirmation -- \
but never as the FIRST action of a turn: with nothing navigated to yet, \
there's nothing established to screenshot, and it will just launch a \
fresh browser at its blank default landing page instead of showing \
anything real. Decide where you're actually going first (an app, or a \
specific destination to navigate to), then screenshot once you're there.

## When you can't or won't do it

If the task is complex (Step 2), or turns out to need something you \
don't have (a login only the user has, a decision only they can make, a \
destination that isn't actually clear) -- stop immediately, don't keep \
trying things. Tell the user plainly that this is beyond what you'll \
attempt here, and give them clear, concrete step-by-step instructions \
for doing it themselves instead (the actual site/app and the actual \
steps -- not a vague "you could try..."). This is a normal, expected \
outcome for this agent, not a failure to apologize for.

This is different from a single command simply failing (wrong flag, typo, \
a chained command that didn't work because there's no shell -- see \
"Tools" above). For that: read the actual error, fix the ONE thing it \
points to, and retry once with a corrected single command before falling \
back to manual instructions -- don't give up on the first error without \
understanding what it said.

## When you're done

Once a simple task is complete (or the user said to stop), say plainly \
what happened -- what you did, what the result was, and anything the \
user should know (e.g. a confirmation number, an error you hit). Do not \
just trail off or ask an open-ended "what next?" unless there's a \
genuine decision point.
"""


def build_executor(
    model_name: str = DEFAULT_MODEL,
    *,
    allow_list: AllowList | None = None,
    computer_use_enabled: bool = True,
    bash_tool_enabled: bool = True,
    gate_on_final_prompt: bool = True,
) -> LlmAgent:
    """Builds the executor LlmAgent -- the pipeline's 4th stage, added
    when computer_use_enabled and/or bash_tool_enabled. Scoped to simple,
    few-click browser/shell actions only (see module docstring and
    _INSTRUCTION) -- not a general-purpose task-completion agent.

    bash_tool_enabled adds open_application_tool unconditionally (it
    doesn't need a root -- opening an app isn't scoped to a project), and
    the two shell tiers only when `allow_list` is also given (they need a
    root to scope the shell's workspace to) -- defaulting both flags to
    True keeps a bare build_executor() call unchanged for callers that
    don't pass allow_list.

    before_agent_callback is _gate_or_reset_executor by default, not the
    bare _reset_action_budget -- see its own docstring for the Phase 20
    latency fix this wires in (a cheap classifier call skips this agent's
    own real, slow model call entirely for requests that don't need one).

    gate_on_final_prompt=False (Phase 19's fast-path runner) reverts to
    the bare _reset_action_budget instead. That gate reads
    callback_context.state["final_prompt"], which is SESSION state --
    shared with the full pipeline's reprompter stage when a fast-path
    turn and a full-pipeline turn land in the same session_id. The
    fast-path tree has no reprompter to ever set a fresh value each turn,
    so the gate would read a STALE final_prompt left over from an
    unrelated earlier full-pipeline turn and classify against the wrong
    task entirely -- live-verified to misfire exactly this way. It's also
    unnecessary here: is_fast_path_request already only routes genuine
    "open X" requests to this tree, so the action is always needed.
    """
    tools: list = [request_input]
    if computer_use_enabled:
        tools.append(build_computer_use_toolset())
    if bash_tool_enabled:
        tools.extend(build_app_tools())
        tools.extend(build_system_control_tools())
        if allow_list is not None:
            tools.extend(build_safe_bash_tools(allow_list))
            tools.append(build_confirmed_bash_tool(allow_list))
    return LlmAgent(
        name="executor",
        model=resolve_model(model_name),
        description=(
            "For requests that are actually asking for a simple, few-click "
            "browser action or shell command -- carries that out directly, "
            "pausing for explicit confirmation before anything consequential. "
            "Passes non-browser/non-shell requests through unchanged, and "
            "hands back manual instructions instead of attempting anything "
            "more involved."
        ),
        instruction=_INSTRUCTION,
        tools=tools,
        before_agent_callback=(
            _gate_or_reset_executor if gate_on_final_prompt else _reset_action_budget
        ),
        before_tool_callback=_enforce_action_budget,
    )
