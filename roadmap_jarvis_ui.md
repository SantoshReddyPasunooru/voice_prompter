# Voice Prompter — "Jarvis" UI & Product Roadmap

A second roadmap, separate from `roadmap.md` (which stays the original Phase
0–9 CLI spec and isn't edited). This one covers turning voice_prompter from
a local CLI tool into a real desktop product: a full-screen, voice-only
assistant UI with a reactive particle visualization, plus accounts and
subscription billing. **This work is sequenced before `roadmap.md`'s Phase 8
(evaluation) and Phase 9 (polish)** — those still apply, just later.

## Goal

Replace the terminal entirely for day-to-day use. Press a global hotkey from
anywhere, speak a request, watch the particle field react, hear the system
ask a clarifying question out loud (never a list of options to pick from —
just a plain question, and whatever you say back is final), and get your
finished, self-contained prompt. No keyboard, no screen reading required.
Underneath, exactly the same pipeline already built in Phases 0–7 (context
gathering, clarifying questions, memory, browser/notes tools, the
self-contained reprompter) keeps doing the work — this phase changes how you
talk to it, not what it does.

## Architecture decisions (stated up front — flag anything wrong here before work starts)

- **Desktop app shell: Electron.** A global push-to-talk hotkey that works
  from anywhere (not just while a browser tab is focused) requires a native
  shell — confirmed with the user. Electron over Tauri: mature ecosystem for
  global hotkeys, audio, and packaging; the shell is a thin UI container, so
  Electron's larger footprint doesn't cost much here. Revisit if bundle size
  becomes a real complaint later.
- **Local-first, not fully cloud-hosted.** The existing Python ADK pipeline
  keeps running locally and keeps doing the same local-machine work it does
  today — reading the user's own files, browser tabs, and Apple Notes. A
  cloud service *can't* do that part; only a local agent can. So: the
  Electron app talks to a **local** WebSocket server (the existing pipeline,
  now exposed as a service instead of a one-shot CLI process) for everything
  voice/context/prompt-related, and talks to a **separate, small cloud
  service** only for accounts and subscription status. This is the one
  decision that makes "local context access" and "cloud accounts/billing"
  coexist without contradiction.
- **Particle rendering: WebGL (Three.js or a lighter GPU-particle library),
  GPU-instanced.** "Millions of particles" at interactive framerates is not
  achievable with per-particle DOM/canvas draws — it needs instanced
  rendering on the GPU. Flagged as a real engineering risk (Phase 10) to
  prototype early, not assume.
- **Text-to-speech: Gemini Live API's own audio output, first choice.**
  Needs verification (Phase 14) — if Live API's bidirectional audio doesn't
  cleanly support synthesizing arbitrary agent-generated text (e.g. the
  clarifier's question) outside of a live conversational turn, fall back to
  a dedicated TTS API (Google Cloud Text-to-Speech, Chirp).
- **Decided: the subscription covers Gemini API usage.** Subscribers don't
  bring their own `GOOGLE_API_KEY` for the desktop app (the free/open CLI
  from `roadmap.md` still works exactly as it does today, BYOK, unaffected
  — this decision is scoped to the new paid desktop product only).
  Consequence: the desktop app's local agent runtime can **never hold a
  real Gemini API key** — anyone could extract it from the installed app
  and run up the business's bill with no subscription at all. Every model
  call instead goes through a new server-side proxy (Phase 17) that checks
  the caller's session/entitlement and meters usage against their plan
  before forwarding to Gemini with the service's own key, which never
  leaves the server. This is the standard pattern for "we pay for the
  API usage" products, and it's why Phase 17 exists as its own phase
  rather than a bullet inside Billing.
- **Payment processor: Stripe**, as the default, reversible choice —
  Checkout + Customer Portal cover subscriptions with the least custom code.
- **Voice-only clarifier mode is a new mode, not a replacement.** The
  existing CLI's keyboard/lettered-options clarifier behavior (Phase 6)
  stays exactly as it is for text/CLI use. The desktop app opts into a new,
  separate instruction mode: one plain open-ended question at a time, no
  lettered options, no "recommended default" — whatever the user says back
  is taken as final, the same way a human assistant would just listen to
  the answer rather than hand you a multiple-choice card.

## Frontend

### Phase 10 — Desktop app shell & particle visualization foundation

**Goal:** a running Electron app with a GPU particle field that visibly
reacts to at least a few hand-triggered states, before any real voice
pipeline is wired in.

- [ ] Scaffold the Electron app: main process, renderer, dev workflow, build
  tooling (Vite is a natural fit for the renderer).
- [ ] Prototype the GPU-instanced particle renderer early, as a risk check —
  confirm millions of particles are actually achievable at interactive
  framerates on typical consumer hardware before committing the rest of the
  phase to this approach.
- [ ] Build the particle field's reactive states (idle / listening /
  thinking / speaking), driven by hand-triggered test events first (no real
  backend yet).
- [ ] Define the visual theme (palette, glow/HUD style) and apply it
  consistently across the shell.
- [ ] Wire the global push-to-talk hotkey (Electron's `globalShortcut`, or a
  native listener) to drive the particle state machine.

**Done when:** launching the app shows an idle particle field; holding the
hotkey visibly shifts it to a "listening" state and releasing shifts it
again — with no backend connection yet.

### Phase 11 — Pure voice conversational UI

**Goal:** the actual Jarvis experience — hotkey, speak, hear a spoken
question back if needed, get a finished prompt, with the particle field
reflecting every stage and *zero* on-screen multiple-choice elements.

- [ ] WebSocket client: connect to the new local backend (Phase 13), handle
  its event stream (state changes, transcript deltas, clarifying-question
  text, final-prompt delivery).
- [ ] Stream mic audio from the renderer to the backend; play back
  synthesized speech audio streamed from the backend.
- [ ] Render only particle state plus an optional live caption line — no
  buttons, no option lists, ever, even if the backend's event happens to
  carry structured options in it.
- [ ] End-to-end UX pass: hotkey down → listening → release → thinking →
  spoken question (if any) → hotkey down to answer → ... → done → delivery
  (clipboard copy + a short spoken confirmation).

**Done when:** "explain the project I'm working on," spoken aloud with no
keyboard touched, produces a spoken clarifying question (if needed) and a
finished, self-contained prompt copied to the clipboard — matching the
Phase 1–7 reprompter output exactly, just reached entirely by voice.

### Phase 12 — Accounts & billing UI

**Goal:** a user can create an account, subscribe, and manage their plan,
without leaving the app.

- [ ] Sign-up / sign-in screens, talking to the new auth service (Phase 15).
- [ ] Subscription plan selection + checkout (Stripe Checkout, embedded or
  hosted redirect).
- [ ] Account/settings screen: manage subscription, connected integrations,
  voice/clarification preferences — replacing manual `voice_prompter.toml`
  editing with an actual UI.

**Done when:** a new user can sign up, subscribe, and immediately use the
voice flow from Phase 11 without touching a config file or terminal.

## Backend

### Phase 13 — Service-ify the local agent runtime

**Goal:** the existing pipeline (`runner.py` and everything behind it) runs
as a persistent local service instead of a one-shot CLI process, with a
real-time protocol the Electron frontend can drive.

- [ ] Wrap the pipeline behind a local WebSocket/HTTP server (FastAPI, or
  ADK's own `api_server`) — reusing `agent.py`'s `app` as-is.
- [ ] Define the event protocol: state changes, transcript deltas,
  clarifying-question text, final-prompt delivery — the contract Phase 11's
  client code is built against.
- [ ] Audio bridge: renderer mic audio in → Gemini Live → transcript;
  synthesized speech out → streamed back to the renderer for playback.
- [ ] Decide and implement session handling for a desktop app (likely one
  active session at a time, vs. the CLI's `--session` flag for parallel
  sessions).
- [ ] Point this service's model calls at the Phase 17 proxy instead of a
  local `GOOGLE_API_KEY` (depends on Phase 17 existing, but the client-side
  change here is small: swap the model client's base URL/auth, nothing
  about the pipeline logic itself changes).

**Done when:** a WebSocket client (a test script is fine) can drive one full
voice turn end to end against the local service, exactly reproducing
today's CLI voice-mode behavior.

### Phase 14 — Voice-only clarifier mode

**Goal:** the clarifier can ask a natural spoken question with no lettered
options, and the system can actually speak it (and the final prompt's
delivery confirmation) out loud.

- [ ] New clarifier instruction mode: one open-ended question per turn, no
  lettered options, no "recommended default" phrasing — whatever the user
  says back is taken as the final answer, full stop.
- [ ] Verify Gemini Live API's audio-output capability for synthesizing the
  clarifier's own generated text (not just live conversational replies); if
  it doesn't fit, integrate a dedicated TTS API as the fallback (see
  architecture note above).
- [ ] Config flag selecting this mode vs. the existing Phase 6
  keyboard/lettered-options mode, so the CLI's behavior is completely
  unaffected.

**Done when:** the same ambiguous request that triggers a lettered-options
question in the CLI instead triggers one spoken, option-free question in
this mode, and any spoken answer resolves it.

### Phase 15 — Accounts & authentication service

**Goal:** a small, separate cloud service for accounts — not the agent
pipeline itself, which stays local (see architecture note above).

- [ ] Sign-up/sign-in (email/password to start; OAuth providers later),
  session/token issuance.
- [ ] Data model: users, their entitlements, and whatever per-account
  settings should sync across the user's machines.
- [ ] Local app integration: store/refresh the session token, gate full
  usage on a valid, active session.

**Done when:** signing up on one machine and signing in on another carries
the same account and subscription status across both.

### Phase 16 — Billing & subscriptions

**Goal:** a real subscription business: plans, checkout, renewals,
cancellations, all reflected in what the app allows.

- [ ] Stripe integration: products/prices per tier, Checkout session
  creation, Customer Portal link for self-service plan changes.
- [ ] Webhooks: subscription created/renewed/canceled/payment-failed → keep
  the entitlement record in sync.
- [ ] Entitlement gating in the local app: check subscription status before
  allowing full usage; define trial/grace-period behavior for lapsed
  payments.
- [ ] Define each plan tier's included Gemini usage allowance, consumed by
  Phase 17's metering — this phase owns the plan/price definitions, Phase
  17 owns enforcing them per request.

**Done when:** subscribing, letting a renewal fail, and then fixing the
payment method all produce the correct entitlement state in the app, driven
entirely by Stripe webhooks.

### Phase 17 — Gemini usage proxy & metering

**Goal:** the desktop app never holds a real Gemini API key. Every model
call from the local agent runtime (Phase 13) is authenticated against the
caller's account and metered against their plan, with the actual Gemini
key living only on the server.

- [ ] Build a server-side proxy endpoint that accepts the local app's
  authenticated requests (the session token from Phase 15) and forwards
  them to Gemini using the service's own key — matching the google-genai
  SDK's request/response shape (or using its custom `http_options`/base-URL
  support) so Phase 13's pipeline code needs minimal change to call it.
- [ ] Point the local agent's model client at the proxy's base URL instead
  of Google's, scoped per authenticated session — no raw Gemini key ever
  ships inside the desktop app bundle.
- [ ] Usage metering: record tokens/requests per user per billing period.
- [ ] Per-plan quota enforcement: once a subscriber exceeds their plan's
  included usage (defined in Phase 16), throttle or reject further calls
  with a clear "upgrade your plan" signal surfaced back to the app, rather
  than a bare error.
- [ ] Cost monitoring: a basic report or dashboard reconciling actual
  Gemini spend against subscription revenue, so pricing can be sanity
  checked against real usage once there are real subscribers.

**Done when:** a request from the desktop app succeeds only when the
caller has an active, non-exhausted subscription, is metered accurately
against their plan's allowance, and the real Gemini API key is never
present anywhere in the installed desktop app or its network traffic to
the client.

### Phase 18 — Packaging, distribution & updates

**Goal:** a real, installable build a non-technical user could run.

- [ ] Electron packaging (`electron-builder`) for macOS first.
- [ ] Code signing and notarization for distribution outside the App Store
  (unsigned builds trigger Gatekeeper warnings on every launch).
- [ ] Auto-update mechanism (`electron-updater` or equivalent).

**Done when:** a packaged `.dmg` installs and runs on a clean Mac with no
Gatekeeper warning, and a version bump auto-updates an already-installed
copy.

## Action layer

Phases 10–18 are about how you *talk to* the assistant and how the business
runs underneath; they don't change what it actually does, which until now was
always the same thing — read context, write a prompt. That changed outside
this roadmap's numbering: a computer-use browser (`agents/executor.py`,
`tools/computer_use.py`) and a two-tier shell (`tools/bash.py`) were added as
the pipeline's 4th stage, specifically scoped to simple, few-click actions
("open YouTube and play a trailer," "open my project in Cursor") with two
live-verified safety properties — mandatory confirmation before anything
consequential, and a hard mechanical cap (action budget + tool-category lock)
backing up instruction text that proved unreliable alone. This phase is what
that unlocks: a deliberate, cataloged set of the everyday things someone does
on their laptop dozens of times a day, built for near-instant response, not
bolted on ad hoc one request at a time.

### Phase 19 — Daily-task fast path

**Goal:** the ordinary, low-stakes things a person does on their laptop all
day — open an app, check the battery, turn the volume down, find a file —
complete in about the time it takes to say them, not several seconds of
pipeline latency per request.

**Architecture decision (flag before work starts): a fast path around the
full pipeline, not just a faster executor.** Every request today pays for
context_gatherer → [clarifier] → reprompter → executor — four stages, each at
least one model call — because the pipeline's job is crafting a *prompt*,
which genuinely needs that reasoning. A daily task doesn't: "what's my battery
percentage" needs zero project context and zero prompt-engineering, so running
it through all four stages is pure, avoidable latency on top of whatever the
executor itself takes. Proposed shape, cheapest first — pick one to prototype,
confirmed against real latency numbers before committing the rest of the
phase to it:

- [ ] **Local heuristic dispatch (try this first):** a deterministic,
  zero-model-call check — pattern/keyword match against the catalog below
  ("open *", "what's my *", "turn * up/down", "take a screenshot", ...) — run
  on the transcript before any agent starts. A match skips straight to a
  lightweight single-agent call (the executor's tools, a short, narrow
  instruction, no context_gatherer/clarifier/reprompter at all); anything
  that doesn't match falls through to today's full pipeline, completely
  unchanged. Risk: false negatives (a daily task phrased unusually falls
  through to the slow path, which is a correctness-preserving failure mode,
  not a broken one) and false positives (misroutes a real prompt-crafting
  request into the fast path, where it should just decline/fall through
  instead of attempting something wrong).
- [ ] **Fallback: a tiny classifier call,** if the heuristic's false-negative
  rate turns out too high in practice — one cheap, fast-model call deciding
  "daily task or prompt request" before the real pipeline starts. Still one
  model call cheaper than the full chain, but no longer zero-latency.
- [ ] Measure both against a recorded set of real daily-task phrasings before
  picking — this phase's whole premise is speed, so it needs actual numbers,
  not an assumption.

**New, purpose-built tools (prefer these over the model writing a shell
command from scratch each time)** — a dedicated tool with 1–2 fixed
parameters is both faster (less for the model to compose and get right) and
narrower to make safe than a free-text command string reaching
`run_safe_bash_tool`/`execute_bash`:

- [ ] `tools/system_controls.py` (macOS, via `osascript`/`pmset`/
  `networksetup`, same established pattern as `tools/browser_tabs.py` and
  `tools/notes.py`): volume (get/set/mute), brightness (get/set — verify a
  clean mechanism exists; may need a key-code simulation fallback), battery
  level/charging status, Wi-Fi network name/on-off, Bluetooth on/off, Do Not
  Disturb/Focus mode (verify the current macOS mechanism — Shortcuts CLI vs.
  `defaults write` vs. System Events — before committing to one).
- [ ] `activate_app(name)` (bring an already-running app forward, distinct
  from `open -a` which also launches it if not running) and `quit_app(name)`
  (confirm-tier — may discard unsaved work the tool can't see).
- [ ] `take_screenshot(save_path=None)` via `screencapture`, distinct from
  computer_use's own screenshot action — this one captures the whole screen
  or a file, not a specific browser tab.
- [ ] Clipboard read/write — `delivery.py` already has a private `pbcopy`
  helper for the final-prompt flow; promote it to a shared, model-facing
  tool rather than writing a second copy here.

**Task catalog** (★ = safe tier, no confirmation; ⚠ = confirm tier, via
`execute_bash` or `request_input`; existing = already works today, no new
work needed):

| Category | Task | Tier | Mechanism |
|---|---|---|---|
| Apps | Open an app, with or without a file/folder argument | ★ existing | `run_safe_bash_tool`'s `open`/`open -a` |
| Apps | Switch to an already-running app | ★ | new `activate_app` tool |
| Apps | Quit an app | ⚠ | new `quit_app` tool, confirmed |
| Apps | Reveal a file/folder in Finder | ★ | `open -R <path>` — add to the safe prefix list |
| Files | Search for a file by name | ★ | `mdfind` — add to the safe prefix list |
| Files | Create a new empty folder | ⚠ | `execute_bash` (`mkdir`) |
| Files | Move a file to Trash / rename / move | ⚠ | `execute_bash` — explicitly "updating," per the user's own bash-scope rule |
| Files | Empty the Trash permanently | ⚠, extra caution | confirm wording must say "permanent, unrecoverable" explicitly |
| System | Battery level / charging status | ★ | new `system_controls.py` tool (`pmset -g batt`) |
| System | Disk space | ★ existing | `df` already in the safe prefix list |
| System | Current date/time | ★ existing | `date` already in the safe prefix list |
| System | Volume up/down/mute/set level | ★ | new `system_controls.py` tool |
| System | Brightness up/down/set level | ★ (pending mechanism verification) | new `system_controls.py` tool |
| System | Wi-Fi network name / on/off | ★ (read) / ⚠ (toggling off mid-task risks losing connectivity) | new `system_controls.py` tool |
| System | Bluetooth on/off | ⚠ pending research (no built-in CLI; needs a dependency like `blueutil`) | — |
| System | Do Not Disturb / Focus mode on/off | ★ pending mechanism verification | new `system_controls.py` tool |
| System | Lock the screen | ⚠ (ends the interactive session; verify it doesn't also kill the backend's own mic capture) | new tool or `execute_bash` |
| System | Sleep the display / sleep the Mac | ⚠ | `execute_bash` (`pmset sleepnow`/`displaysleepnow`) |
| System | Restart / shut down | Out of scope for this phase | kills the very backend process serving the request — needs its own design, not a quick add |
| Clipboard | Read / write clipboard text | ★ | promote `delivery.py`'s `pbcopy` helper; add a `pbpaste` read tool |
| Screenshots | Capture the whole screen / a region to a file | ★ | new `take_screenshot` tool (`screencapture`) |
| Web | Quick factual lookup ("what's the weather," "what time is it in Tokyo") | ★ existing | `google_search`, text-only answer — no browser needed, the fastest path available |
| Web | Open a specific site and do one obvious thing on it | ★/⚠ existing | computer_use, already scoped to exactly this in Phase [today's executor work] |
| Dev | git status/log/diff, run tests, lint | ★ existing | already in the safe prefix list |
| Communication | Send a message/email, post something | ⚠, always, no fast path | inherently consequential — explicitly NOT part of the "instant" subset; set this expectation up front so "fast daily tasks" doesn't quietly start meaning "fast message-sending" |

**Safety carry-overs from the executor work this builds on** (not redone,
just reaffirmed as still in force for every new tool above): mandatory
confirmation before anything consequential is still enforced the same way
(`request_input`/`adk_request_confirmation`, unified in `runner.py`); the
action budget and tool-category lock still apply if a daily-task request
somehow ends up in the full executor path instead of the fast path; no new
tool here gets a bespoke, ad hoc confirmation mechanism of its own.

**Done when:** a recorded set of everyday phrasings ("open Spotify," "what's
my battery at," "turn the volume down," "find my resume," "take a
screenshot") each complete end to end inside the fast path with no
project-context or clarifying-question overhead, every confirm-tier action
in the catalog still asks before running, and the full prompt-crafting
pipeline's behavior is provably unchanged for anything that isn't a daily
task (same requests, same outputs, before and after this phase).
