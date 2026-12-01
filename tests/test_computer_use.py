from google.adk.tools.computer_use.base_computer import ComputerEnvironment
from google.adk.tools.computer_use.computer_use_toolset import ComputerUseToolset

from voice_prompter.tools.computer_use import (
    DEFAULT_EXCLUDED_ACTIONS,
    DEFAULT_SCREEN_SIZE,
    PlaywrightComputer,
    build_computer_use_toolset,
)


def test_build_computer_use_toolset_returns_a_toolset():
    assert isinstance(build_computer_use_toolset(), ComputerUseToolset)


def test_build_computer_use_toolset_returns_a_fresh_instance_each_time():
    # Each agent run gets its own browser session, not a shared singleton
    # reused across unrelated requests.
    assert build_computer_use_toolset() is not build_computer_use_toolset()


def test_build_computer_use_toolset_excludes_drag_and_hold_primitives_by_default():
    # Phase 20: mouse_down/up and key_down/up are low-level primitives
    # this project's executor (scoped to simple, few-click actions) never
    # has a legitimate use for. Live-measured these don't move the
    # latency needle (see roadmap_jarvis_ui.md Phase 20) -- excluded
    # anyway as a correctly-scoped schema, not as a latency fix.
    toolset = build_computer_use_toolset()
    assert toolset._excluded_predefined_functions == list(DEFAULT_EXCLUDED_ACTIONS)


def test_build_computer_use_toolset_can_override_the_exclusion_list():
    toolset = build_computer_use_toolset(excluded_predefined_functions=())
    assert toolset._excluded_predefined_functions == []


async def test_playwright_computer_reports_the_browser_environment():
    computer = PlaywrightComputer()
    assert await computer.environment() == ComputerEnvironment.ENVIRONMENT_BROWSER


async def test_playwright_computer_reports_its_configured_screen_size():
    computer = PlaywrightComputer(screen_size=(1024, 768))
    assert await computer.screen_size() == (1024, 768)


async def test_playwright_computer_defaults_to_a_visible_window():
    # The whole point is a window the user can watch and interrupt, not a
    # silent background automation -- headless=True must be opted into.
    computer = PlaywrightComputer()
    assert computer._headless is False


def test_default_screen_size_matches_what_playwright_computer_defaults_to():
    assert PlaywrightComputer()._screen_size == DEFAULT_SCREEN_SIZE
