# Voice Prompter

Speak a rough idea out loud. Get back a finished, self-contained prompt —
or, for everyday tasks, just have it done.

![Voice Prompter desktop app, idle state](docs/screenshots/desktop-idle.jpg)

## The problem this solves

Typing a good prompt takes work: gathering context, stating constraints,
anticipating what a model will need to know. Most people don't do that —
they type a half-formed sentence and get a half-formed answer back.

Voice Prompter removes the typing and the prompt-engineering both. You
press a hotkey, say what you want in plain, messy, spoken language
("explain the auth bug in my project" / "can you open Chrome" / "write me
a prompt for a landing page"), and release. Behind that one gesture:

- Your **own project's files, browser tabs, and notes** get read for
  real context — not guessed at.
- If something's genuinely ambiguous, it asks **one plain spoken
  question** — never a multiple-choice menu.
- The result is either a **polished, ready-to-paste prompt** (copied to
  your clipboard automatically) or, for things that are actually just
  daily tasks ("open Spotify," "what's my battery at"), the **action
  itself gets taken** instead of making you paste a prompt into something
  else just to open an app.

It ships two ways: a plain CLI for anyone who just wants this at a
terminal, and a full desktop app ("Jarvis") — a reactive particle-field
UI, a global push-to-talk hotkey, spoken responses, no keyboard required.

## How a request actually flows

```
  speak ──▶ Gemini Live transcription ──▶ pipeline ──▶ delivery
                                             │
              ┌──────────────────────────────┴───────────────────────────┐
              │                                                          │
     "open Spotify" / "what's my       "explain the bug in my project"   │
      battery at" (recognized                                            │
      daily-task shape, or                        │                      
      Action mode forced)                          ▼                      
              │                     context_gatherer  (reads your actual
              ▼                           │           project files/tabs/
          executor                        ▼           notes — real content,
      (opens the app, reads               clarifier    not a guess)
       battery, clicks the                │  (asks ONE plain question,
       button — reports what              │   only if genuinely needed)
       it actually did)                    ▼
              │                       reprompter
              │                  (writes the finished,
              │                   self-contained prompt)
              │                            │
              │                      ┌─────┴─────┐
              │                      │ obviously  │
              │                      │ an action? │
              │                      └─────┬─────┘
              │                       yes ──┴── no
              │                        │         │
              │                        ▼         ▼
              │                    executor   clipboard
              │                 (takes the     copy +
              │                   action)    spoken "done"
              └────────────────────┬──────────────┘
                                   ▼
                     spoken confirmation of what
                       actually happened
```

A small "is this even worth the full pipeline?" classifier sits in front
of all of this too: casual remarks like "can you hear me?" get an
instant, direct, natural reply with none of the above — the pipeline
exists to craft prompts and take actions, not to chat.

## The three modes

The desktop app has a small Action / Auto / Prompt toggle:

| Mode | What it does |
|---|---|
| **Auto** (default) | The system decides — daily task → acts directly; prompt-crafting request → writes you a prompt; small talk → just answers. |
| **Action** | Always acts directly, even for phrasing the auto-detector wouldn't recognize as an obvious action. |
| **Prompt** | Always writes a prompt, even for something that reads as an obvious action ("open Chrome" becomes a *prompt about* opening Chrome, not an actual click). |

Each mode tints the particle field its own color, so the UI itself
reflects what the system is about to do with what you say next.

## Architecture

**Backend — Python, on top of [Google's ADK](https://google.github.io/adk-docs/)**
(`src/voice_prompter/`)

- `agents/` — the actual pipeline, as ADK `LlmAgent`s chained in a
  `SequentialAgent`:
  - `context_gatherer.py` — reads real project files, browser tabs
    (`tools/browser_tabs.py`), and notes (`tools/notes.py`); read-only
    by design.
  - `clarifier.py` — asks at most one plain, open-ended question when
    something's genuinely missing (no lettered multiple-choice).
  - `reprompter.py` — writes the finished, self-contained prompt a
    tool-less model could act on directly.
  - `executor.py` — the one stage allowed to take real actions: a real
    Chromium browser (`tools/computer_use.py`), a scoped shell
    (`tools/bash.py`), app lifecycle and system controls
    (`tools/apps.py`, `tools/system_controls.py`). Every consequential
    action pauses for explicit confirmation first.
- `speech/live_transcriber.py` — streams microphone audio to the
  **Gemini Live API** for real-time transcription (filler-word removal,
  custom vocabulary, spoken self-corrections).
- `fast_path.py` / `small_talk.py` — the cheap, zero-or-near-zero-cost
  checks that skip the full pipeline for obvious daily tasks and casual
  small talk, respectively.
- `runner.py` — the programmatic entry point; owns session persistence
  (SQLite-backed, so history survives restarts) and routes each turn to
  the right one of three agent trees (full pipeline / bare executor /
  prompt-only pipeline) depending on mode and request shape.
- `server.py` — a local WebSocket service exposing all of the above to
  the desktop app, plus speech synthesis for spoken responses.
- `cli.py` — the terminal entry point (`voice-prompter`), for using the
  whole pipeline without the desktop app at all.
- `tts.py` — text-to-speech for spoken questions/confirmations.

**Frontend — Electron desktop app** (`desktop/`)

- `electron/main.cjs` — spawns the Python backend as a child process,
  registers the global push-to-talk hotkey (works from any app, not
  just while the window is focused), and captures backend logs.
- `src/particles.js` + `src/boids.js` — a GPU-instanced, ~300k-particle
  field (Three.js) that reacts to conversation state (idle / listening
  / thinking / speaking) and the selected mode, driven by a single
  moving flock center rather than per-particle noise.
- `src/main.js` — the state machine tying the hotkey, mic capture, and
  WebSocket events together; renders *only* particle state and a caption
  line — deliberately no buttons, no option lists, no chat history.
- `src/mic.js` / `src/vad.js` — microphone capture and silence
  detection for hands-free mode.
- `src/backend.js` — the WebSocket client talking to `server.py`.

## Using it

### CLI

```bash
uv sync
cp .env.example .env   # add your GOOGLE_API_KEY (free at aistudio.google.com/apikey)
uv run voice-prompter
```

### Desktop app (dev mode)

```bash
uv sync
cd desktop && npm install
npm run dev
```

Hold **Right ⌘** to talk, release to send. Double-tap **Left ⌘** for a
hands-free, silence-terminated conversation. **Esc** cancels. **Tab**
cycles the Action/Auto/Prompt mode.

## Project status

This project is built in phases, tracked in two roadmaps:

- [`roadmap.md`](roadmap.md) — the core CLI pipeline (transcription,
  context gathering, clarifying questions, delivery).
- [`roadmap_jarvis_ui.md`](roadmap_jarvis_ui.md) — the desktop app and
  action-taking layer (particle UI, push-to-talk, daily-task fast path,
  the Action/Auto/Prompt toggle, latency work).

Both are living documents, updated as phases ship and get live-verified
against the real pipeline — not just reasoned about.
