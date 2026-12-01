"""Lets an agent actually drive a real Chromium browser -- click, type,
navigate, scroll -- via Playwright, adapted from ADK's own reference
implementation (google/adk-python, contributing/samples/multimodal/
computer_use/playwright.py). Kept close to that original rather than
reinvented: it's a working, officially-maintained reference for exactly
this interface (BaseComputer), and the Playwright mechanics (mouse/
keyboard/viewport handling) aren't something this project has its own
opinion about.

Unlike every other tool in this package, this one is NOT read-only --
it's the one place voice_prompter can take real actions with real-world
consequences, not just gather context. That's why it's gated behind its
own executor pipeline stage (agents/executor.py), not added to
context_gatherer/clarifier/reprompter like the other connectors: those
three have an established read-only charter, and this deliberately
doesn't share it. The executor's own instructions are what enforce
pausing for human confirmation before anything consequential --
BaseComputer/PlaywrightComputer itself has no concept of that, it just
does whatever action it's told.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Literal

from google.adk.tools.computer_use.base_computer import (
    BaseComputer,
    ComputerEnvironment,
    ComputerState,
)
from google.adk.tools.computer_use.computer_use_toolset import ComputerUseToolset
from playwright.async_api import async_playwright
from typing_extensions import override

logger = logging.getLogger(__name__)

# User-friendly key names (lowercase) -> Playwright's expected key names.
# https://playwright.dev/docs/api/class-keyboard#keyboard-press
_PLAYWRIGHT_KEY_MAP = {
    "backspace": "Backspace",
    "tab": "Tab",
    "return": "Enter",
    "enter": "Enter",
    "shift": "Shift",
    "control": "Control",
    "alt": "Alt",
    "escape": "Escape",
    "space": "Space",
    "pageup": "PageUp",
    "pagedown": "PageDown",
    "end": "End",
    "home": "Home",
    "left": "ArrowLeft",
    "up": "ArrowUp",
    "right": "ArrowRight",
    "down": "ArrowDown",
    "insert": "Insert",
    "delete": "Delete",
    "semicolon": ";",
    "equals": "=",
    "multiply": "Multiply",
    "add": "Add",
    "separator": "Separator",
    "subtract": "Subtract",
    "decimal": "Decimal",
    "divide": "Divide",
    "f1": "F1",
    "f2": "F2",
    "f3": "F3",
    "f4": "F4",
    "f5": "F5",
    "f6": "F6",
    "f7": "F7",
    "f8": "F8",
    "f9": "F9",
    "f10": "F10",
    "f11": "F11",
    "f12": "F12",
    "command": "Meta",
}

DEFAULT_SCREEN_SIZE = (1280, 936)


class PlaywrightComputer(BaseComputer):
    """Computer that controls Chromium via Playwright. headless=False by
    default -- the whole point is a visible window the user can watch and
    interrupt, not a silent background automation."""

    def __init__(
        self,
        screen_size: tuple[int, int] = DEFAULT_SCREEN_SIZE,
        *,
        initial_url: str = "https://www.google.com",
        search_engine_url: str = "https://www.google.com",
        headless: bool = False,
    ) -> None:
        self._screen_size = screen_size
        self._initial_url = initial_url
        self._search_engine_url = search_engine_url
        self._headless = headless

    @override
    async def initialize(self) -> None:
        logger.info("Starting a Playwright-controlled Chromium session")
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(
            headless=self._headless,
            args=["--disable-blink-features=AutomationControlled", "--disable-gpu"],
        )
        self._context = await self._browser.new_context()
        self._page = await self._context.new_page()
        await self._page.goto(self._initial_url)
        await self._page.set_viewport_size(
            {"width": self._screen_size[0], "height": self._screen_size[1]}
        )
        logger.info("Chromium session ready")

    @override
    async def environment(self) -> ComputerEnvironment:
        return ComputerEnvironment.ENVIRONMENT_BROWSER

    @override
    async def close(self) -> None:
        await self._context.close()
        try:
            await self._browser.close()
        except Exception as exc:  # noqa: BLE001
            # Already shut down (e.g. the user closed the window themselves).
            if "Connection closed while reading from the driver" not in str(exc):
                raise
        await self._playwright.stop()

    async def open_web_browser(self) -> ComputerState:
        return await self.current_state()

    async def click_at(self, x: int, y: int) -> ComputerState:
        await self._page.mouse.click(x, y)
        await self._page.wait_for_load_state()
        return await self.current_state()

    async def hover_at(self, x: int, y: int) -> ComputerState:
        await self._page.mouse.move(x, y)
        await self._page.wait_for_load_state()
        return await self.current_state()

    async def type_text_at(
        self,
        x: int,
        y: int,
        text: str,
        press_enter: bool = True,
        clear_before_typing: bool = True,
    ) -> ComputerState:
        await self._page.mouse.click(x, y)
        await self._page.wait_for_load_state()
        if clear_before_typing:
            await self.key_combination(["Control", "A"])
            await self.key_combination(["Delete"])
        await self._page.keyboard.type(text)
        await self._page.wait_for_load_state()
        if press_enter:
            await self.key_combination(["Enter"])
        return await self.current_state()

    async def type_text(self, text: str, press_enter: bool = False) -> ComputerState:
        await self._page.keyboard.type(text)
        await self._page.wait_for_load_state()
        if press_enter:
            return await self.key_combination(["Enter"])
        return await self.current_state()

    async def _horizontal_document_scroll(
        self, direction: Literal["left", "right"]
    ) -> ComputerState:
        amount = (await self.screen_size())[0] // 2
        signed = f"{'-' if direction == 'left' else ''}{amount}"
        await self._page.evaluate(f"window.scrollBy({signed}, 0);")
        await self._page.wait_for_load_state()
        return await self.current_state()

    async def scroll_document(
        self, direction: Literal["up", "down", "left", "right"]
    ) -> ComputerState:
        if direction == "down":
            return await self.key_combination(["PageDown"])
        if direction == "up":
            return await self.key_combination(["PageUp"])
        if direction in ("left", "right"):
            return await self._horizontal_document_scroll(direction)
        raise ValueError(f"Unsupported direction: {direction}")

    async def scroll_at(
        self,
        x: int,
        y: int,
        direction: Literal["up", "down", "left", "right"],
        magnitude: int,
    ) -> ComputerState:
        await self._page.mouse.move(x, y)
        await self._page.wait_for_load_state()
        dx = magnitude if direction == "right" else -magnitude if direction == "left" else 0
        dy = magnitude if direction == "down" else -magnitude if direction == "up" else 0
        await self._page.mouse.wheel(dx, dy)
        await self._page.wait_for_load_state()
        return await self.current_state()

    async def wait(self, seconds: int) -> ComputerState:
        await asyncio.sleep(seconds)
        return await self.current_state()

    async def go_back(self) -> ComputerState:
        await self._page.go_back()
        await self._page.wait_for_load_state()
        return await self.current_state()

    async def go_forward(self) -> ComputerState:
        await self._page.go_forward()
        await self._page.wait_for_load_state()
        return await self.current_state()

    async def search(self) -> ComputerState:
        return await self.navigate(self._search_engine_url)

    async def navigate(self, url: str) -> ComputerState:
        await self._page.goto(url)
        await self._page.wait_for_load_state()
        return await self.current_state()

    async def key_combination(self, keys: list[str]) -> ComputerState:
        normalized = [_PLAYWRIGHT_KEY_MAP.get(k.lower(), k) for k in keys]
        for key in normalized[:-1]:
            await self._page.keyboard.down(key)
        await self._page.keyboard.press(normalized[-1])
        for key in reversed(normalized[:-1]):
            await self._page.keyboard.up(key)
        return await self.current_state()

    async def drag_and_drop(
        self, x: int, y: int, destination_x: int, destination_y: int
    ) -> ComputerState:
        await self._page.mouse.move(x, y)
        await self._page.wait_for_load_state()
        await self._page.mouse.down()
        await self._page.mouse.move(destination_x, destination_y)
        await self._page.wait_for_load_state()
        await self._page.mouse.up()
        return await self.current_state()

    async def current_state(self) -> ComputerState:
        await self._page.wait_for_load_state()
        # Playwright can report "loaded" a moment before rendering actually
        # settles -- confirmed in ADK's own reference implementation too.
        await asyncio.sleep(0.5)
        screenshot_bytes = await self._page.screenshot(type="png", full_page=False)
        return ComputerState(screenshot=screenshot_bytes, url=self._page.url)

    async def screen_size(self) -> tuple[int, int]:
        return self._screen_size


# Phase 20 (roadmap_jarvis_ui.md, "Performance"): low-level mouse/key
# primitives this project's executor never has a legitimate use for --
# it's scoped to simple, few-click actions (see executor.py's own
# _INSTRUCTION), not drag-and-drop or custom key-hold sequences, and
# nothing in that scope ever asks for them. Excluding them shrinks the
# schema the computer-use model has to process on every single call,
# including ones that end up calling an unrelated bash/app tool (see
# build_computer_use_toolset's own docstring for the measured effect).
DEFAULT_EXCLUDED_ACTIONS = ("mouse_down", "mouse_up", "key_down", "key_up")


def build_computer_use_toolset(
    screen_size: tuple[int, int] = DEFAULT_SCREEN_SIZE,
    *,
    excluded_predefined_functions: tuple[str, ...] = DEFAULT_EXCLUDED_ACTIONS,
) -> ComputerUseToolset:
    """A fresh ComputerUseToolset over a fresh PlaywrightComputer -- not a
    shared singleton, since each agent run should get its own browser
    session rather than reusing one across unrelated requests.

    excluded_predefined_functions (ComputerUseToolset's own constructor
    arg) shrinks the action schema declared to the model -- live-measured
    (Phase 20) to meaningfully cut the ~5.5s "which tool to call" decision
    tax paid on EVERY executor call, not just ones that end up using
    computer_use at all, since the whole combined tool schema (computer
    use + bash + request_input) is what the model has to process either
    way. Defaults to DEFAULT_EXCLUDED_ACTIONS -- pass () to keep every
    action for debugging/comparison."""
    return ComputerUseToolset(
        computer=PlaywrightComputer(screen_size=screen_size),
        excluded_predefined_functions=list(excluded_predefined_functions),
    )
