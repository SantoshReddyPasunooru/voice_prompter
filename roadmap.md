# Voice Prompter — Roadmap

A voice-driven prompt enhancer built on **Google ADK (Agent Development Kit)**.
You speak a rough idea; the system asks a quick question if something important
is unclear, then turns it into a detailed, well-structured, context-aware prompt
that another LLM can act on.

## How it works

```
 ┌────────────┐  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐  ┌────────────────┐  ┌──────────┐
 │ 1. Capture │─▶│ 2. Transcribe  │─▶│ 3. Gather      │─▶│ 4. Clarify     │─▶│ 5. Reprompt    │─▶│ Deliver  │
 │ mic/system │  │ Gemini Live API│  │ context        │  │ ask the user   │  │ transcript +   │  │ clipboard│
 │ audio      │  │ (streaming)    │  │ files, notes,  │  │ only if needed │  │ context +      │  │ / file   │
 │            │  │                │  │ tabs, memory   │  │ (0–3 questions)│  │ answers→prompt │  │          │
 └────────────┘  └────────────────┘  └────────────────┘  └────────────────┘  └────────────────┘  └──────────┘
```

1. **Capture**: stream voice from the microphone, earphones/headset, or system audio while a hotkey is held.
2. **Transcribe**: stream the audio to the **Gemini Live API** (`gemini-3.5-transcribe-live`), showing live captions while you speak and returning a cleaned-up final transcript when you stop.
3. **Gather context**: pull in only what is relevant to what was said — project files and structure, notes, open browser tabs, and past prompts.
4. **Clarify**: if something important is ambiguous and the context doesn't answer it, ask the user up to 3 short questions (answered by voice or keyboard). Clear requests skip this step.
5. **Reprompt**: an LLM combines the transcript, the context, and any answers into a detailed, clear, high-performing prompt.

## Architecture in ADK

The pipeline maps onto an ADK `SequentialAgent`. Each step writes its result to
session state with `output_key`, and the next step reads it with `{placeholder}`
templating in its instruction.

| Step | Component | Writes to state |
|---|---|---|
| Transcription | Gemini Live API session (`google-genai` SDK, no agent) | `transcript` |
| Context gathering | `LlmAgent` with context tools (files, MCP filesystem, notes search, browser tabs, memory) | `context_bundle` |
| Clarification | `LlmAgent` with an `ask_user` tool that pauses the run with `RequestInput` | `clarifications` |
| Reprompting | `LlmAgent` (no tools, strong instruction) | `final_prompt` |
| Orchestration | `SequentialAgent`: context gathering → clarification → reprompting, inside a resumable `App` | — |

Audio capture and transcription happen **before** the agents run. The recorder
streams microphone chunks into a Live API transcription session, and the final
transcript becomes the user message for the `SequentialAgent`.

### Why Live *Transcription*, not a Live *Agent*

The Live API has two modes over the same WebSocket connection:

| | Live Agent (`gemini-3.8-live`) | Live Transcription (`gemini-3.5-transcribe-live`) |
|---|---|---|
| What it does | Listens, reasons, and speaks back | Speech → text only |
| Output | Audio (+ text) | Streaming text |
| Fit here | Poor — pays for spoken replies we don't need, and re-bills the whole conversation every turn | Exactly the transcription step |

The reasoning (context gathering, clarification, and reprompting) is done by our
own ADK agents, so we only need the Live API to turn speech into text. ADK's
`GeminiSTT` wraps the same model, but it is built for voice agents that talk back
(`CascadeLive`), so calling the `google-genai` SDK directly is simpler. The SDK is
already installed as a dependency of `google-adk`.

### Context strategy: pull, don't push

Dumping every file, note, and tab into one prompt overflows the context window,
adds latency, and makes the model reason worse. Context gathering is
**pull-based**:

1. **Cheap overview, gathered up front in plain Python (no LLM):** project tree,
   key manifests, and open tab titles/URLs. These are small and collected in
   parallel while the user is still speaking.
2. **Deep reads on demand:** the `context_gatherer` agent sees the overview and the
   transcript, then calls tools to read only the specific files, notes, or pages
   that matter.
3. **Budgeted output:** everything is condensed into a `context_bundle` with a hard
   token limit before it reaches the next step.

| Context source | ADK mechanism | How it enters context | Phase |
|---|---|---|---|
| Project structure & code | `get_project_tree` tool + `search_files` / `read_file` tools | Tree first, then specific files | 2 |
| Wider file access | `McpToolset` → `@modelcontextprotocol/server-filesystem`, read-only `tool_filter` | Agent lists / searches / reads allowed folders | 2 |
| Open browser tabs | `list_open_tabs` / `read_tab_text` tools (AppleScript on macOS) | Tab titles/URLs first, then text of relevant tabs | 7 |
| Notes (Markdown / Obsidian / Apple Notes) | `search_notes(query)` tool over a local vector index | Semantic search returns relevant snippets | 7 |
| Past prompts & preferences | ADK memory service + `load_memory` tool | Agent recalls earlier sessions when useful | 7 |
| Session bloat control | `EventsCompactionConfig` / `ContextFilterPlugin` on the `App` | Older events summarized or trimmed | 5 |

### Clarification strategy: ask little, ask late

Questions cost the user time, so the clarifier is strict about when it asks:

- **Ask after context gathering, not before.** Many "questions" are answered by the
  project itself (which framework, which file, which service). The clarifier only
  sees ambiguity the context couldn't resolve, and can ask sharper questions —
  "you have two auth services, `auth-api` and `legacy-auth`; which one?"
- **Ask only when the answer changes the prompt materially.** Anything else becomes
  a stated assumption in the final prompt instead of a question.
- **Few, easy questions:** at most 3 per round and 2 rounds. Each question comes
  with 2–4 suggested options and a recommended default, so "the first one" or
  "use the defaults" is a complete answer.
- **Always skippable:** "skip" or "just go" proceeds with the defaults, and the
  reprompter lists them as assumptions.

### Proposed layout

```
voice_prompter/
├── roadmap.md
├── pyproject.toml
├── .env.example
├── voice_prompter.toml       # non-secret settings (integration flags)
├── src/voice_prompter/       # `adk web src` discovers the agent here
│   ├── agent.py              # App(root_agent=SequentialAgent(...), resumable)
│   ├── config.py             # settings, .env loading, model resolution
│   ├── runner.py             # run_text(): programmatic entry point
│   ├── agents/
│   │   ├── context_gatherer.py
│   │   ├── clarifier.py      # decides whether to ask, writes `clarifications`
│   │   └── reprompter.py
│   ├── tools/
│   │   ├── fs_tools.py       # get_project_tree, search_files, read_file, project_summary
│   │   ├── mcp.py            # read-only McpToolset for the filesystem server
│   │   ├── ask_user.py       # pauses the run with RequestInput, returns the answers
│   │   ├── browser_tools.py  # list_open_tabs, read_tab_text
│   │   ├── notes_tools.py    # search_notes over the local vector index
│   │   └── safety.py         # path allow-list, secret blocking, redaction
│   ├── context/
│   │   ├── overview.py       # cheap up-front snapshot (tree, manifests, tab titles)
│   │   └── notes_index.py    # builds / refreshes the notes vector index
│   ├── speech/
│   │   ├── live_transcriber.py   # Gemini Live API transcription session
│   │   └── vocabulary.py         # builds custom_vocabulary from project files
│   ├── audio/
│   │   ├── recorder.py       # streams 16 kHz PCM chunks from mic / system audio
│   │   └── devices.py
│   ├── prompts/              # instruction templates
│   └── cli.py                # hotkey → stream → transcribe → agents (+ questions) → deliver
└── tests/
```

### ADK integrations

The [ADK integrations catalog](https://adk.dev/integrations/) has 100+ pre-built
tools and plugins. We adopt only the ones that serve this pipeline: every extra
tool on the context agent makes it slower and more likely to pick the wrong one.
Integrations from external services are **opt-in per user** (enabled in config
only when the user connects that account) so the default tool list stays small.

**Core — adopted in the phase listed:**

| Integration | What it gives us | Phase |
|---|---|---|
| MCP tools (`McpToolset`) | Read-only filesystem server for allowed folders | 2 |
| [Agent Threat Rules (ATR)](https://adk.dev/integrations/atr-guardrail/) (`adk-atr-guardrail`) | Local, rule-based plugin that blocks prompt injection and tampered tool arguments — no API key or network. Needs ADK ≥ 2.0 | 2 |
| [Reflect and Retry plugin](https://adk.dev/integrations/) (`ReflectAndRetryToolPlugin`) | Retries failing tool calls (e.g. a file that moved) instead of failing the whole run | 2 |
| [Files Retrieval](https://adk.dev/integrations/filesretrieval/) (`FilesRetrieval`, `google-adk[extensions]`) | Semantic search over a local docs/notes folder with Gemini embeddings. Re-indexes the whole folder on start, so fine for small folders | 7 |
| [Chroma](https://adk.dev/integrations/) | Persistent local vector store for large notes folders (incremental indexing instead of re-indexing on every start) | 7 |
| [Unstructured](https://adk.dev/integrations/) | Parses PDFs, Word, slides, and images so they can be indexed with the notes | 7 |
| [Database Memory Service](https://adk.dev/integrations/) | SQL-backed persistent memory across sessions (replaces `InMemoryMemoryService`) | 7 |
| [Phoenix](https://adk.dev/integrations/) or [Langfuse](https://adk.dev/integrations/) | Open-source tracing of every model and tool call, with latency and token cost per step | 8 |

**Optional context connectors — opt-in per user:**

| Integration | Context it adds | Phase |
|---|---|---|
| [GitHub](https://adk.dev/integrations/) / [GitLab](https://adk.dev/integrations/) | Issues, PRs, and pipelines related to the project being discussed | 7 |
| [Notion](https://adk.dev/integrations/) | Notes and docs stored in Notion | 7 |
| [Google Apps Toolsets](https://adk.dev/integrations/) | Google Docs, Calendar, and Gmail as context (read-only scopes) | 7 |
| [Linear](https://adk.dev/integrations/) / [Atlassian](https://adk.dev/integrations/) / [Asana](https://adk.dev/integrations/) | The ticket or task the user is working on | 7 |
| [Google Search](https://adk.dev/integrations/) | Web grounding for library names or recent APIs. Use `GoogleSearchTool(bypass_multi_tools_limit=True)` so it can sit next to our function tools | 7 |
| [Google Developer Knowledge](https://adk.dev/integrations/) | Official Google developer docs for Google-related prompts | 7 |

**Worth evaluating:**

| Integration | Why it might fit | Phase |
|---|---|---|
| [Perseus Context](https://adk.dev/integrations/perseus/) (`adk-perseus-context`) | Builds context locally from `@file` / `@search` / `@memory` rules into the agent's instructions — no index or extra LLM call. Could replace parts of `context/overview.py` | 2 |
| [Perseus Vault Memory](https://adk.dev/integrations/perseus-vault/) | Local, encrypted alternative to the Database Memory Service | 7 |
| [Model Consult](https://adk.dev/integrations/) | Use a fast model for most prompts, and escalate hard ones to a stronger model | 8 |
| [AG-UI](https://adk.dev/integrations/ag-ui/) / [CopilotKit](https://adk.dev/integrations/copilotkit/) | Ready-made chat UI with streaming and built-in human-in-the-loop prompts (good fit for clarifying questions) | 9 |
| [A2UI](https://adk.dev/integrations/a2ui/) | Agent-generated UI: show clarifying questions as option cards and the final prompt as an editable card | 9 |

**Not adopted:** payments, ads/marketing, CRM, cloud databases, code-execution
sandboxes, and bash tools. They don't serve the pipeline, and anything that can
write or execute would undo the read-only safety model.

---

## Phase 0 — Foundation

**Goal:** a clean project skeleton that runs in `adk web` and from a script.

**Spec:** [docs/specs/phase-0-foundation.md](docs/specs/phase-0-foundation.md)

- [ ] Replace the sample weather agent in `multi_agent/agent1` with the new package layout under `src/voice_prompter/`.
- [ ] `uv` project on Python 3.13; `pyproject.toml` with `google-adk>=2.15,<3` (brings in `google-genai`; 2.0+ is required by the ATR guardrail plugin), `litellm`, `python-dotenv`, and dev tools (`pytest`, `pytest-asyncio`, `ruff`). `sounddevice` is added in Phase 4.
- [ ] Create a Gemini API key in [Google AI Studio](https://aistudio.google.com/apikey). No Google Cloud project or `gcloud` login is needed.
- [ ] `.env.example` documenting `GOOGLE_API_KEY` (transcription, and Gemini agents if used) and optionally `OPENROUTER_API_KEY`.
- [ ] Pick the default agent model(s); keep model names configurable through env (Gemini directly, or OpenRouter via `LiteLlm`).
- [ ] Wrap the root agent in an ADK `App` with `ResumabilityConfig(is_resumable=True)`. Plugins (guardrails, retry, compaction, tracing) are registered here, and resumability lets a run pause for clarifying questions (Phase 6).
- [ ] Programmatic runner (`InMemoryRunner` + `run_async`) so the pipeline can be called from the CLI, not just the dev UI.
- [ ] Config file listing which optional integrations are enabled (all off by default).
- [ ] Add `.adk/`, `__pycache__/`, `.env` to `.gitignore`.

**Done when:** `adk web` loads the agent and a script can send it a text message and print the reply.

---

## Phase 1 — Reprompter core (text in, prompt out)

**Goal:** build the most valuable piece first, with typed input standing in for voice.

- [ ] `reprompter` `LlmAgent` with a strong instruction that turns a raw request into a structured prompt:
  - Role / persona for the target LLM
  - Goal and success criteria
  - Relevant context (filled in from Phase 2)
  - Constraints, assumptions, and open questions
  - Expected output format
- [ ] Handle leftover speech artifacts without changing the user's intent. (Smart transcription in Phase 3 removes most filler words, but typed or verbatim input may still contain them.)
- [ ] Never invent requirements; mark guesses as assumptions.
- [ ] Output modes: `concise`, `detailed`, and target-specific (e.g. coding agent vs. general chat).
- [ ] Save `final_prompt` via `output_key`.

**Done when:** pasting a messy, spoken-style sentence produces a clean, detailed prompt you'd actually use.

---

## Phase 2 — Context gathering: files and project structure

**Goal:** enrich the prompt with the files that matter, without dumping the whole disk into the LLM.

"All the files in the system" is far too large for any context window, so this
phase is about **finding the relevant** files and summarizing them within a
token budget (see *Context strategy* above). Browser tabs, notes, and memory come
in Phase 7, once the core loop works.

**Safety first** (`tools/safety.py`, used by every context tool):

- [ ] Path **allow-list** of scope roots (current project by default, plus folders like `~/projects`, `~/notes`). Never `/` or the whole home folder.
- [ ] Block secrets: `.env*`, `*.pem`, `*.key`, `id_rsa*`, `~/.ssh`, `credentials.json`, keychains, and browser profile folders (cookies, saved passwords).
- [ ] Redact token-like strings (API keys, JWTs) from anything read before it reaches the LLM.
- [ ] Ignore rules: respect `.gitignore`, and skip `node_modules`, `.venv`, `.git`, `__pycache__`, build output, binaries, and large files.

**Tools:**

- [ ] `get_project_tree(root, max_depth=3)` — compact ASCII tree (`os.walk` with ignore rules) so the agent knows where things live before reading anything.
- [ ] `project_summary()` — languages, frameworks, and key manifests (`package.json`, `pyproject.toml`, README).
- [ ] `search_files(query)` — filename and content search (ripgrep).
- [ ] `read_file(path, max_lines)` — bounded reads through the safety layer.
- [ ] Read-only **MCP filesystem server** for wider folders (requires Node.js):

  ```python
  from google.adk.tools.mcp_tool import McpToolset, StdioConnectionParams
  from mcp import StdioServerParameters

  fs_mcp = McpToolset(
      connection_params=StdioConnectionParams(
          server_params=StdioServerParameters(
              command="npx",
              args=["-y", "@modelcontextprotocol/server-filesystem", *ALLOWED_ROOTS],
          ),
      ),
      tool_filter=["read_text_file", "list_directory", "directory_tree", "search_files"],
  )
  ```

  `tool_filter` keeps the agent read-only: the server also exposes `write_file`,
  `edit_file`, and `move_file`. Check the exact tool names against the installed
  server version.

**Agent:**

- [ ] `context/overview.py` builds the cheap up-front snapshot (tree + manifests) in plain Python, in parallel with transcription.
- [ ] `context_gatherer` `LlmAgent` gets the transcript and the overview, decides which files are relevant, reads only those, and writes a compact `context_bundle` (paths, short excerpts, why each matters).
- [ ] The bundle also notes **unresolved ambiguities** (e.g. "two auth services found") for the clarifier in Phase 6.
- [ ] Hard token budget on the bundle, and a cap on tool calls so gathering stays fast (target: a few seconds).
- [ ] `vocabulary.py`: extract project terms (package names, frameworks, key identifiers, folder names) for transcription biasing in Phase 3.

**Integrations** (see *ADK integrations* above):

- [ ] Register the **Agent Threat Rules** plugin on the `App` to block prompt injection and tampered tool arguments before they reach the model or a tool.
- [ ] Register `ReflectAndRetryToolPlugin` so a failed file read is retried rather than ending the run.
- [ ] Evaluate **Perseus Context** as a replacement for the hand-built overview: compare speed and prompt quality on the same requests.

**Done when:** a request like "fix the login bug in my auth service" pulls in the actual auth files and the final prompt references them, and `.env` or key files never appear in the bundle.

---

## Phase 3 — Live transcription (Gemini Live API)

**Goal:** stream audio to the Live API and get accurate live captions plus a clean final transcript.

**Engine:** [Gemini Live API — Live Transcription](https://ai.google.dev/gemini-api/docs/live-api/live-transcribe)
with the `gemini-3.5-transcribe-live` model, through the `google-genai` SDK
(`client.aio.live.connect`).

This phase is built and tested by streaming a **WAV file in chunks**, so it
doesn't depend on the microphone work in Phase 4.

- [ ] `LiveTranscriber` in `speech/live_transcriber.py` that opens a session with:
  - `response_modalities=["TEXT"]`
  - `input_audio_transcription` with `mode="SMART"`, `language_codes` (e.g. `["en-US"]`, or empty for auto-detect), and `custom_vocabulary`
  - automatic activity detection **disabled**, so push-to-talk controls turn boundaries
- [ ] Push-to-talk mapping: hotkey down → `activity_start`; stream audio with `send_realtime_input`; hotkey up → `activity_end`.
- [ ] Audio format: raw 16-bit PCM, 16 kHz, mono, little-endian, in ~100 ms chunks, `mime_type="audio/pcm;rate=16000"`.
- [ ] Read server events:
  - `interim_input_transcription` → live captions while speaking (display only).
  - `input_transcription` → final text. In `SMART` mode this is the **whole session's transcript so far**, so replace the buffer instead of appending.
- [ ] **Smart transcription:** removes filler words, stutters, and false starts, and supports spoken corrections ("actually, make that Postgres, not MySQL").
- [ ] **Custom vocabulary:** pass project terms from Phase 2 (up to 1,000 allowed; ~100 works best) so words like "pytest" or "FastAPI" are spelled right.
- [ ] Handle the 10-minute session limit (warn, then close and finalize).
- [ ] Clear errors for a missing API key, rate limits, and dropped connections.
- [ ] Keep transcription behind a small interface so other engines can be swapped in:
  - `gemini-3.5-transcribe` (non-streaming file upload, cheaper, no live captions)
  - Google Cloud Speech-to-Text V2 / Chirp 3 (enterprise data residency)
  - local `faster-whisper` (offline)

**Done when:** streaming a recorded WAV shows interim captions and produces a clean final transcript, with project terms spelled correctly.

---

## Phase 4 — Audio capture

**Goal:** stream audio from the mic, a headset/earphones, or system audio into the live transcriber.

- [ ] Add the `sounddevice` dependency; device listing and selection, remembering the last choice.
- [ ] Stream 16 kHz mono 16-bit PCM in ~100 ms chunks through an `asyncio` queue into `LiveTranscriber` (resample if the device runs at 44.1/48 kHz).
- [ ] Push-to-talk global hotkey: hold to talk, release to finish.
- [ ] Optionally save the raw audio for debugging and evaluation.
- [ ] **System audio on macOS:** this needs a loopback device such as BlackHole, or ScreenCaptureKit; document the setup and detect when it's missing.
- [ ] Handle the macOS microphone permission prompt gracefully.

**Done when:** holding the hotkey and speaking shows live captions, and releasing it produces the final transcript.

---

## Phase 5 — End-to-end pipeline and delivery

**Goal:** one action from voice to a ready-to-use prompt.

- [ ] Root `SequentialAgent`: context_gatherer → reprompter (the clarifier slots in between in Phase 6).
- [ ] `cli.py`: hotkey → stream audio to the Live API → final transcript → run the agents → show the result.
- [ ] Warm up: open the Live session and pre-compute the project vocabulary in the background, so the first word isn't lost.
- [ ] Delivery options: copy to clipboard, save to a file, print to terminal, and optionally paste into the active app.
- [ ] Show the transcript next to the final prompt so the user can spot mistranscriptions.
- [ ] Quick follow-up edits by voice or text ("make it shorter", "add tests") using the same ADK session.
- [ ] Prompt history stored with ADK sessions (`.adk/session.db`).
- [ ] Add `EventsCompactionConfig` (or `ContextFilterPlugin`) to the `App` so long follow-up sessions don't overflow the context window.

**Done when:** hotkey → speak → a polished, context-aware prompt is on the clipboard within a few seconds of releasing the key.

---

## Phase 6 — Clarifying questions

**Goal:** when a request is ambiguous in a way that matters, ask the user a few quick questions before writing the prompt — and stay out of the way when it's clear.

ADK supports pausing a run for user input: a tool **yields a `RequestInput`**,
the runner stops and saves a checkpoint (the `App` is resumable since Phase 0),
the app shows the question, and the next `run_async` call with the user's answer
**resumes the same run** with `tool_context.resume_inputs` filled in.

```python
from google.adk.events import RequestInput
from google.adk.tools import ToolContext

def ask_user(questions: list[dict], tool_context: ToolContext):
    """Asks the user up to 3 clarifying questions, each with options and a default."""
    answers = tool_context.resume_inputs.get("clarify")
    if not answers:
        tool_context.state["pending_questions"] = questions  # for the CLI/UI to render
        yield RequestInput(interrupt_id="clarify", message=format_questions(questions))
        return
    yield {"answers": str(answers)}
```

**Clarifier agent** (`agents/clarifier.py`):

- [ ] Runs **after** context gathering and reads the transcript plus `{context_bundle}`, including the ambiguities flagged in Phase 2.
- [ ] Decides whether anything is ambiguous **and** would change the prompt materially. If not, it writes "no questions" and the run continues straight to the reprompter.
- [ ] Otherwise calls `ask_user` with at most 3 questions, each with 2–4 options and a recommended default. Never asks what the context already answers.
- [ ] At most 2 rounds; after that, remaining unknowns become assumptions.
- [ ] Writes the answers (and any defaults used) to `clarifications` via `output_key`; the reprompter includes them and lists skipped ones as assumptions.
- [ ] Runs on a fast, cheap model (e.g. Flash-Lite) — it's a short decision, not long writing.

**Answering:**

- [ ] **Keyboard:** numbered options in the CLI; `Enter` accepts the defaults.
- [ ] **Voice:** hold the hotkey and answer; the same `LiveTranscriber` transcribes it. The clarifier maps answers like "the second one", "yes", or "use the defaults" to the options.
- [ ] "Skip" / "just go" proceeds immediately with defaults.
- [ ] Optional timeout: if there's no answer after N seconds, continue with defaults.
- [ ] Optional: read the questions aloud with a Gemini TTS model (`gemini-3.8-flash-lite-tts`) for hands-free use.

**Settings:**

- [ ] Clarification mode: `off` / `auto` (default — ask only when it matters) / `always` (at least confirm the goal for big tasks).
- [ ] Per-project override (e.g. `off` for quick one-liners, `auto` for coding projects).

**Done when:** "fix the login bug" in a repo with two auth services triggers one question with both services as options; a clear request like "add a docstring to `parse_config` in `config.py`" goes through with no questions; and answering by voice or with `Enter` resumes the run and the answers show up in the final prompt.

---

## Phase 7 — More context sources: browser tabs, notes, memory

**Goal:** let the agent use what you're currently looking at and what you've written before — still pulled on demand, never dumped in.

### Open browser tabs

ADK can't read a running browser directly, so a small tool bridges to it.

- [ ] **macOS (default): AppleScript via `osascript`.** Works with your real, already-open browser — no relaunch needed.
  - `list_open_tabs()` → title + URL of every tab (Chrome, Brave, Edge, Arc, Safari), plus which tab is active.
  - `read_tab_text(tab)` → visible page text of one tab. Chrome-family browsers need *View → Developer → Allow JavaScript from Apple Events*; Safari needs the equivalent *Develop* menu setting.
  - macOS asks once for Automation permission per browser; detect and explain a refusal.
- [ ] Fallback for public pages: fetch the URL and extract the text server-side (won't work for logged-in pages).
- [ ] Not used:
  - Chrome's `--remote-debugging-port`: since Chrome 136 it no longer works with your normal profile, only with a separate one that doesn't have your real tabs.
  - Puppeteer and Playwright MCP servers: by default they launch their own browser, so they can't see your existing tabs.
- [ ] Overview includes only tab **titles and URLs**; page text is read only for tabs the agent picks.
- [ ] Skip sensitive sites (banking, email, password managers) with a configurable deny-list.
- [ ] **Prompt-injection guard:** treat page text as untrusted data. Wrap it in clear delimiters, tell the agent never to follow instructions found inside it, and keep all tools read-only so a malicious page can't make the agent read `~/.ssh` or write files.

### Notes and personal knowledge base

Listing files isn't enough once there are hundreds of notes; the agent needs semantic search.

- [ ] Sources: Markdown / Obsidian folders first; Apple Notes (via AppleScript export) later. Notion through the Notion integration below.
- [ ] Start with ADK's **Files Retrieval** tool (`FilesRetrieval`) on the notes folder: no custom indexing code needed.
- [ ] When the folder gets large, move to `context/notes_index.py` with the **Chroma** integration as a persistent index, refreshed incrementally when files change.
- [ ] Use **Unstructured** to parse PDFs, Word files, and slides so they can be indexed alongside Markdown.
- [ ] Notes go through the same secret-blocking and redaction layer before indexing. Indexing sends note text to the embedding model, so the folder list is opt-in.
- [ ] `search_notes(query, k=5)` tool returning the top snippets with their file paths.

### Memory across sessions

- [ ] ADK memory service plus the `load_memory` tool, so the agent can recall earlier prompts, preferences, and project facts. Start with `InMemoryMemoryService`, then switch to the **Database Memory Service** (or **Perseus Vault Memory**) so memory survives restarts.
- [ ] Save each finished session to memory with `add_session_to_memory`.
- [ ] Remember answers to clarifying questions (e.g. "always use `pytest`", "target is Claude Code") so the clarifier doesn't ask the same thing twice.

### Optional connectors (opt-in per user)

- [ ] **GitHub / GitLab:** open issues and PRs for the current repo.
- [ ] **Notion** and **Google Apps Toolsets** (Docs, Calendar, Gmail) with read-only scopes.
- [ ] **Linear / Atlassian / Asana:** the ticket being worked on.
- [ ] **Google Search** (`GoogleSearchTool(bypass_multi_tools_limit=True)`) and **Google Developer Knowledge** for up-to-date library and API facts.
- [ ] Each connector is enabled only after the user connects the account, so a default install keeps a small, fast tool list.

**Done when:** saying "turn what I'm reading into a task for my project" pulls the active tab's content plus the right project files, and "like last time" recalls the earlier prompt.

---

## Phase 8 — Quality and evaluation

**Goal:** prove the prompts are actually better, and keep them that way.

- [ ] Evaluation set: recorded or typed requests paired with expected prompt qualities.
- [ ] Transcription accuracy check on the recorded set (with vs. without custom vocabulary, `SMART` vs. `VERBATIM`).
- [ ] ADK evaluation (`adk eval`) plus an LLM-as-judge rubric: clarity, completeness, faithfulness to intent, correct context use.
- [ ] Clarification checks: clear requests should trigger **no** questions; ambiguous ones should trigger the right question; track how often users skip questions (a high skip rate means it's asking too much).
- [ ] Unit tests for context tools (allow-list, secret blocking, redaction, budgets), browser tools, and audio utilities.
- [ ] Prompt-injection tests: pages and notes containing hostile instructions must not change the agent's behavior.
- [ ] Track latency and cost per stage (audio minutes, transcript tokens, agent tokens) with **Phoenix** or **Langfuse** tracing.
- [ ] Try **Model Consult**: a fast model by default, escalating to a stronger one for complex prompts; compare quality and cost.

**Done when:** changes to instructions or models can be compared with numbers instead of gut feel.

---

## Phase 9 — Polish (stretch)

- [ ] Menu-bar app or small desktop UI (live captions, status, device picker, history). Consider **AG-UI** or **CopilotKit** for the streaming chat parts.
- [ ] Clarifying questions as clickable option cards (CopilotKit human-in-the-loop or **A2UI**), still answerable by voice.
- [ ] Settings screen for connecting and disconnecting optional integrations, and for the clarification mode.
- [ ] Voice editing of the final prompt: reopen a `SMART` session with `source_text` set to the prompt and edit it by speaking ("remove the testing section").
- [ ] Per-project profiles (default scope, target LLM, prompt style, extra vocabulary, clarification mode).
- [ ] Packaging for easy install (`pipx` or a macOS app bundle).

---

## Cost estimate

Gemini API paid-tier prices (the free tier costs nothing, but Google may use free-tier data to improve its products):

| Model | Audio in | Text out | Total |
|---|---|---|---|
| `gemini-3.5-transcribe-live` (default) | $0.005/min | $0.004/min | **~$0.009/min** |
| `gemini-3.5-transcribe` (non-streaming fallback) | $0.003/min | $0.002/min | ~$0.005/min |
| Cloud Speech-to-Text Chirp 3 (fallback) | — | — | $0.016/min, 60 free min/month |

Typical usage, with a 30-second spoken prompt:

- One prompt: about **$0.0045** for transcription.
- 100 prompts a day (50 minutes): about **$0.45/day, ~$13.50/month**.

The agents (context gathering, clarification, and reprompting) are billed
separately by whichever model provider is chosen, and will usually cost more than
transcription because they receive file context. The clarifier adds one short
call on a cheap model (well under a cent per prompt), plus a few seconds of audio
when questions are answered by voice.

---

## Open decisions

- **Agent model provider:** Gemini directly vs. OpenRouter through LiteLLM (model choice flexibility). Transcription always uses the Gemini API, so this only affects the agents.
- **Smart vs. verbatim transcription:** `SMART` gives cleaner input, but rewrites wording; `VERBATIM` keeps exactly what was said and leaves cleanup to the reprompter.
- **Clarification default:** `auto` (ask only when it matters) vs. `off` for speed; and whether unanswered questions time out to defaults.
- **Free vs. paid tier:** free is fine for development; paid keeps your audio out of Google's training data.
- **Context scope:** which folders are on the allow-list by default (current project only, or also `~/projects` and a notes folder).
- **Notes source:** where your notes live (Markdown/Obsidian folder, Apple Notes, Notion) — decides the first notes connector.
- **First optional connectors:** which accounts matter most to you (GitHub, Notion, Google Docs, Linear/Jira) — these get built first in Phase 7.
- **Browser:** which browser to support first (Chrome, Brave, Edge, Arc, or Safari).
- **Primary interface:** CLI + hotkey first, or a desktop UI from the start.
