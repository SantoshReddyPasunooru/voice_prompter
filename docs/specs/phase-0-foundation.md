# Phase 0 — Foundation: Spec

**Roadmap:** [Phase 0 — Foundation](../../roadmap.md#phase-0--foundation)
**Status:** Draft
**Goal:** a clean, reproducible project skeleton whose agent runs in `adk web`, from
the command line, and from tests — so every later phase only adds features, never
plumbing.

---

## 1. Scope

### In scope

- Python project setup with `uv` (pinned Python, locked dependencies, project-local virtual environment).
- Package skeleton under `src/voice_prompter/`.
- Settings loaded from `.env` and a small TOML config file, validated at startup.
- Model selection by environment variable: Gemini directly, or any LiteLLM provider (e.g. OpenRouter).
- A **placeholder** root agent wrapped in a resumable ADK `App`.
- A programmatic runner (`run_text`) and a CLI that sends text and prints the reply.
- Offline tests (no API calls) plus one opt-in live smoke test.
- Cleanup of the old `multi_agent/` sample, `.gitignore` update, and `git init`.

### Out of scope (later phases)

| Item | Phase |
|---|---|
| Real reprompter instruction and output format | 1 |
| Context tools, MCP, ATR guardrail, retry plugin | 2 |
| Live transcription (`google-genai` live session) | 3 |
| Audio capture (`sounddevice`), hotkeys | 4 |
| `SequentialAgent` pipeline, clipboard delivery, compaction | 5 |
| Clarifying questions (`RequestInput`) | 6 |

Folders for later phases (`agents/`, `tools/`, `speech/`, `audio/`, `context/`,
`prompts/`) are **not** created in Phase 0; each phase creates what it needs.

---

## 2. Environment facts (checked Nov 27, 2026)

| Item | Current state | Decision |
|---|---|---|
| Default `python3` | Apple Python 3.9.6 | Not used — too old (ADK needs ≥ 3.11) |
| Anaconda Python | 3.13, with `google-adk` 2.15.0 installed globally | Not used for this project, to avoid relying on global packages |
| `uv` | 0.10.4 | **Used** for the virtual environment, dependencies, and running commands |
| Node.js / `npx` | v26.13.1 | Not needed until Phase 2 (MCP filesystem server) |
| Latest `google-adk` on PyPI | 2.15.1 (requires Python ≥ 3.11) | Pin `google-adk>=2.15,<3` |
| Gemini API key | In root `.env`, verified; all roadmap models available | Reused |
| OpenRouter key | In `multi_agent/agent1/.env` | Moved to root `.env` during cleanup |
| Git | Not a repository yet | `git init` in this phase |

All commands in this spec run through `uv run …` so they use the project's
`.venv`, not Anaconda's `adk`.

---

## 3. Target layout after Phase 0

```
voice_prompter/
├── .env                      # secrets (git-ignored) — already exists
├── .env.example              # documented variables, no real values
├── .gitignore
├── .python-version           # 3.13
├── pyproject.toml
├── uv.lock
├── voice_prompter.toml       # non-secret settings (integration flags)
├── roadmap.md
├── docs/specs/phase-0-foundation.md
├── src/
│   └── voice_prompter/       # ADK agent package (adk web src)
│       ├── __init__.py       # from . import agent
│       ├── __main__.py       # python -m voice_prompter → cli.main()
│       ├── agent.py          # root_agent + app
│       ├── config.py         # settings, .env loading, model resolution
│       ├── runner.py         # run_text(): programmatic entry point
│       └── cli.py            # voice-prompter "text"
└── tests/
    ├── conftest.py
    ├── test_config.py
    ├── test_agent.py
    ├── test_runner.py
    └── test_live_smoke.py    # skipped unless RUN_LIVE_TESTS=1
```

**Why `src/`:** `adk web <dir>` discovers agents by walking `<dir>` recursively.
Pointing it at `src/` keeps it out of `.venv/`, `tests/`, and `docs/`. The roadmap's
layout uses the same tree, just under `src/`.

**Removed:** `multi_agent/` (sample weather agent), root `__pycache__/`, and root
`.adk/` (old dev-UI session database).

---

## 4. Detailed requirements

### 4.1 `pyproject.toml`

- Project name `voice-prompter`, version `0.1.0`, `requires-python = ">=3.11"`.
- Build backend: `hatchling`, with the package at `src/voice_prompter`.
- Runtime dependencies:
  - `google-adk>=2.15,<3` (brings in `google-genai`)
  - `litellm` (OpenRouter and other non-Gemini providers)
  - `python-dotenv`
- Dev dependency group: `pytest`, `pytest-asyncio`, `ruff`.
- Console script: `voice-prompter = "voice_prompter.cli:main"`.
- Ruff: line length 100, target `py311`, rules `E`, `F`, `I`, `UP`, `B`.
- Pytest: `asyncio_mode = "auto"`, register a `live` marker.
- `sounddevice` is **deferred to Phase 4** (the roadmap lists it in Phase 0; it isn't used until audio capture).

### 4.2 Environment variables (`.env` / `.env.example`)

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GOOGLE_API_KEY` | Yes, when any Gemini model is used | — | Gemini API (agents now; transcription in Phase 3) |
| `GOOGLE_GENAI_USE_VERTEXAI` | No | `FALSE` | Use AI Studio, not Vertex AI |
| `OPENROUTER_API_KEY` | Only for `openrouter/…` models | — | OpenRouter through LiteLLM |
| `VP_MODEL` | No | `gemini-3.1-flash-lite` | Model for the agent(s) |
| `VP_LOG_LEVEL` | No | `WARNING` | Python logging level |

`.env.example` lists every variable with a placeholder value and a one-line
comment. It must never contain a real key.

### 4.3 `voice_prompter.toml`

Non-secret settings, committed to git. Phase 0 only defines the integration flags
from the roadmap, all off:

```toml
[integrations]
github = false
gitlab = false
notion = false
google_apps = false
linear = false
atlassian = false
asana = false
google_search = false
google_developer_knowledge = false
```

A missing file means "all off". Unknown keys are rejected with a clear error,
so typos don't silently disable something.

### 4.4 `config.py`

- On import, load `.env` from the **project root** (found by walking up from the
  package directory to the folder containing `pyproject.toml`), with
  `override=False` so real environment variables win. This makes `adk web`, the
  CLI, and tests behave the same regardless of the working directory.
- `Settings` — a frozen dataclass with `model`, `log_level`, `integrations`
  (dict of name → bool), and `project_root`.
- `load_settings() -> Settings` reads env vars and `voice_prompter.toml`.
- `resolve_model(name: str) -> str | LiteLlm`:
  - Names without a `/` (e.g. `gemini-3.1-flash-lite`) → returned as a string;
    ADK uses Gemini through `google-genai`.
  - `provider/model` names (e.g. `openrouter/openai/gpt-4o-mini`) → `LiteLlm(model=name)`.
- `check_credentials(model_name)` raises `ConfigError` with an actionable message:
  - Gemini model without `GOOGLE_API_KEY` → "Set GOOGLE_API_KEY in .env (get one at https://aistudio.google.com/apikey)".
  - `openrouter/…` without `OPENROUTER_API_KEY` → equivalent message.
- No secret values are ever logged or included in error messages.

### 4.5 `agent.py`

- `root_agent`: an `LlmAgent` named `voice_prompter`, model from
  `resolve_model(settings.model)`, with a short placeholder instruction:
  "You are the Voice Prompter placeholder agent. Reply in one or two sentences."
  Phase 1 replaces this with the reprompter.
- `app`: `App(name="voice_prompter", root_agent=root_agent,
  resumability_config=ResumabilityConfig(is_resumable=True), plugins=[])`.
  - The `App` name **matches the package folder name**, which `adk web` uses as the app name.
  - Resumability is on now so Phase 6 (clarifying questions) needs no restructuring.
  - `plugins` is the single place later phases register ATR, retry, compaction, and tracing.
- `adk web` / `adk run` pick up the module-level `app` first (and fall back to
  `root_agent`), so both names are exported.
- `__init__.py` contains `from . import agent`, as ADK's agent discovery requires.

### 4.6 `runner.py`

```python
async def run_text(text: str, *, user_id: str = "local", session_id: str | None = None) -> str:
    """Sends one user message to the app and returns the final reply text."""
```

- Builds one `InMemoryRunner(app=app)` per process (module-level, lazily created).
- Creates the session if `session_id` is `None` or doesn't exist yet; reuses it otherwise, so follow-up turns share history.
- Sends `types.Content(role="user", parts=[types.Part.from_text(text=text)])` through `runner.run_async`.
- Returns the text of the final response event (`event.is_final_response()`); raises `RuntimeError` if the run ends with no text.
- Calls `check_credentials` before the first run, so a missing key fails fast with the friendly message.

### 4.7 `cli.py` and `__main__.py`

- `voice-prompter "your text"` → prints the reply to stdout, exit code `0`.
- `voice-prompter` with no argument → reads text from stdin (so `echo "…" | voice-prompter` works).
- `--model NAME` overrides `VP_MODEL` for one run.
- `ConfigError` → message on stderr, exit code `2`. Any other error → short message on stderr (full traceback only with `VP_LOG_LEVEL=DEBUG`), exit code `1`.
- `python -m voice_prompter …` behaves the same.

### 4.8 `.gitignore`

Keep `.env` and `.adk/`; add `.venv/`, `__pycache__/`, `*.pyc`, `.pytest_cache/`,
`.ruff_cache/`, `dist/`, `*.egg-info/`, `.DS_Store`.

### 4.9 Cleanup and git

1. Copy `OPENROUTER_API_KEY` from `multi_agent/agent1/.env` into the root `.env` (value never printed).
2. Delete `multi_agent/`, root `__pycache__/`, and root `.adk/`.
3. `git init`, then confirm `git status` does **not** list `.env`, then make the first commit.

---

## 5. Tests

All tests except the live one run **offline**: no API keys needed, no network.

| Test file | Checks |
|---|---|
| `test_config.py` | Gemini names resolve to strings; `openrouter/…` resolves to `LiteLlm`; missing keys raise `ConfigError` with the right hint and no secret in the message; missing TOML → all integrations off; unknown TOML key → error; `VP_MODEL` default |
| `test_agent.py` | `app.name == "voice_prompter"`; `app.root_agent is root_agent`; resumability is enabled; `plugins` is a list |
| `test_runner.py` | Using a stub model (a small `BaseLlm` subclass returning fixed text): `run_text` returns that text; a second call with the same `session_id` sees the first turn in the session history |
| `test_live_smoke.py` | Marked `live`; skipped unless `RUN_LIVE_TESTS=1`. Sends "Reply with the word OK." to the real default model and asserts a non-empty reply |

`conftest.py` provides fixtures that set and clear env vars and point
`config` at a temporary TOML file, so tests never read the real `.env`.

---

## 6. Acceptance criteria

Phase 0 is done when all of these pass on a fresh clone (after creating `.env`):

1. `uv sync` creates `.venv` with Python 3.13 and installs from `uv.lock`.
2. `uv run ruff check .` and `uv run ruff format --check .` report no issues.
3. `uv run pytest` passes with no network access.
4. `RUN_LIVE_TESTS=1 uv run pytest -m live` passes with the real key.
5. `uv run voice-prompter "Say hello in five words."` prints a reply.
6. `VP_MODEL=openrouter/openai/gpt-4o-mini uv run voice-prompter "hi"` prints a reply through OpenRouter.
7. Removing `GOOGLE_API_KEY` and running the CLI prints the friendly "Set GOOGLE_API_KEY…" message and exits with code `2`.
8. `uv run adk web src` lists **voice_prompter**, and chatting with it in the browser returns replies.
9. `git status` shows no `.env`, `.venv/`, or `__pycache__/`.

---

## 7. Implementation order

1. Cleanup (§4.9 steps 1–2), `.gitignore`, `git init`.
2. `pyproject.toml`, `.python-version`, `uv sync`.
3. `config.py` + `test_config.py`.
4. `agent.py`, `__init__.py` + `test_agent.py`.
5. `runner.py` + `test_runner.py`.
6. `cli.py`, `__main__.py`.
7. `.env.example`, `voice_prompter.toml`.
8. Live smoke test, then run the full acceptance checklist; first commit.

---

## 8. Open questions

- **Default model:** `gemini-3.1-flash-lite` is the cheapest option and is fine for a placeholder. Phase 1 may move the reprompter to `gemini-3.8-flash` (the roadmap's recommended split).
- **Old sample agent:** this spec deletes `multi_agent/`. If you want to keep it for reference, it can move to `examples/` instead.
