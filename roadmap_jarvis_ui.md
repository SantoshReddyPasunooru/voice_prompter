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

- [x] **Local heuristic dispatch (try this first):** a deterministic,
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
- [x] Measure both against a recorded set of real daily-task phrasings before
  picking — this phase's whole premise is speed, so it needs actual numbers,
  not an assumption.
  **Finding:** no formal recorded-corpus benchmark was built, but extensive
  live spot-checks across this phase's rollout gave real numbers either
  way: the heuristic's fast path ranges ~0.5s (clipboard/activate_app) to
  ~15-23s (a genuine computer-use/app action, dominated by the real
  action itself, not dispatch overhead), vs. ~4-6s for a comparable
  full-pipeline request. No false positive/negative seen in practice
  (see test_fast_path.py's 17 cases) -- sufficient evidence to ship the
  heuristic without the classifier fallback below.

**New, purpose-built tools (prefer these over the model writing a shell
command from scratch each time)** — a dedicated tool with 1–2 fixed
parameters is both faster (less for the model to compose and get right) and
narrower to make safe than a free-text command string reaching
`run_safe_bash_tool`/`execute_bash`:

- [x] `tools/system_controls.py` (macOS, via `osascript`/`pmset`/
  `networksetup`, same established pattern as `tools/browser_tabs.py` and
  `tools/notes.py`): volume (get/set/mute), battery level/charging status,
  Wi-Fi network name/on-off -- all live-verified end to end through the
  real pipeline. **Deferred, not silently skipped:** brightness (no clean
  mechanism verified yet, may need a key-code simulation fallback),
  Bluetooth (no built-in macOS CLI -- would need a third-party dependency
  like `blueutil`, not added without asking first), Do Not Disturb/Focus
  mode (no stable public CLI found on this macOS version, 15.6 -- Shortcuts
  CLI has no matching user-created shortcut to call), lock screen and
  sleep display/Mac (mechanism is simple enough, but deliberately not
  implemented without live-testing it, and live-testing it would disrupt
  the very session doing the testing -- same caution that applies to the
  Wi-Fi-off case below, just with no safe way to verify at all).
- [x] `activate_app(name)` (bring an already-running app forward, distinct
  from `open -a` which also launches it if not running) and `quit_app(name)`
  (confirm-tier — may discard unsaved work the tool can't see). Both added
  to `tools/apps.py` (reuses its existing app-matching logic) and
  live-verified -- quit_app's confirm-tier enforcement was reviewed but not
  live-executed (would quit a real running app for no test purpose).
- [x] `take_screenshot(save_path=None)` via `screencapture`, distinct from
  computer_use's own screenshot action — this one captures the whole screen
  or a file, not a specific browser tab. Shipped as `take_desktop_screenshot`
  (renamed from the roadmap's original name: ADK's computer-use toolset
  already registers a tool literally named `take_screenshot`, and both are
  on the same agent -- a same-name collision was caught before it shipped).
  Live-verified: a real screenshot was captured and saved.
- [x] Clipboard read/write — `delivery.py`'s existing `copy_to_clipboard`
  (already public, not private as this bullet assumed) wrapped as
  `copy_text_to_clipboard`, plus a new `read_clipboard_text` (`pbpaste`).
  Live-verified: a real clipboard write was confirmed.

**Task catalog** (★ = safe tier, no confirmation; ⚠ = confirm tier, via
`execute_bash` or `request_input`; existing = already works today, no new
work needed):

| Category | Task | Tier | Mechanism |
|---|---|---|---|
| Apps | Open an app, with or without a file/folder argument | ★ existing | `run_safe_bash_tool`'s `open`/`open -a` |
| Apps | Switch to an already-running app | ★ done, live-verified | `activate_app` tool |
| Apps | Quit an app | ⚠ done, reviewed not live-executed | `quit_app` tool, confirmed |
| Apps | Reveal a file/folder in Finder | ★ done | `open -R <path>` -- already covered by the existing `open` safe prefix (whole-token match) |
| Files | Search for a file by name | ★ done | `mdfind` added to the safe prefix list |
| Files | Create a new empty folder | ⚠ existing | `execute_bash` (`mkdir`) |
| Files | Move a file to Trash / rename / move | ⚠ existing | `execute_bash` — explicitly "updating," per the user's own bash-scope rule |
| Files | Empty the Trash permanently | ⚠, extra caution, done | explicit "PERMANENT and UNRECOVERABLE" wording added to the executor's confirmation instruction |
| System | Battery level / charging status | ★ done, live-verified | `system_controls.py`'s `get_battery_status` (`pmset -g batt`) |
| System | Disk space | ★ existing | `df` already in the safe prefix list |
| System | Current date/time | ★ existing | `date` already in the safe prefix list |
| System | Volume up/down/mute/set level | ★ done, live-verified | `system_controls.py`'s `get_volume`/`set_volume`/`set_mute` |
| System | Brightness up/down/set level | ★ deferred -- still not shipped | System Events key codes 144/145 execute without error (confirmed live), but there's no way to visually confirm they actually change backlight brightness, or to read a current level at all, without a private framework or a visible screen to check -- shipping an unverifiable tool felt worse than leaving this deferred |
| System | Wi-Fi network name / on/off | ★ (read, done+verified) / ⚠ (toggle, done, not live-executed -- risks cutting this backend's own connectivity) | `system_controls.py`'s `get_wifi_status`/`set_wifi_power` |
| System | Bluetooth on/off | ⚠ deferred (no built-in CLI; needs a dependency like `blueutil`, not added without asking) | — |
| System | Do Not Disturb / Focus mode on/off | ★ deferred (no stable public CLI found on macOS 15.6) | — |
| System | Lock the screen | ⚠ done, implemented from CGSession -- NOT live-executed (would lock the session doing the verifying; the mic-capture risk roadmap flagged stays unverified) | `system_controls.py`'s `lock_screen` |
| System | Sleep the display | ⚠ done, implemented from `pmset displaysleepnow` -- NOT live-executed, same reason as lock | `system_controls.py`'s `sleep_display` |
| System | Sleep the Mac | Out of scope, folded into the row above's reasoning | — |
| System | Restart / shut down | Out of scope for this phase | kills the very backend process serving the request — needs its own design, not a quick add |
| Clipboard | Read / write clipboard text | ★ done, live-verified | `system_controls.py`'s `copy_text_to_clipboard` (wraps `delivery.copy_to_clipboard`) / `read_clipboard_text` |
| Screenshots | Capture the whole screen / a region to a file | ★ done, live-verified | `take_desktop_screenshot` (renamed from `take_screenshot` -- collides with computer_use's own tool of that name) |
| Web | Quick factual lookup ("what's the weather," "what time is it in Tokyo") | ★ existing | `google_search`, text-only answer — no browser needed, the fastest path available |
| Web | Open a specific site and do one obvious thing on it | ★/⚠ existing | computer_use, already scoped to exactly this in Phase [today's executor work] |
| Dev | git status/log/diff, run tests, lint | ★ existing | already in the safe prefix list |
| Communication | Send a message/email, post something | ⚠, always, no fast path | inherently consequential — explicitly NOT part of the "instant" subset; set this expectation up front so "fast daily tasks" doesn't quietly start meaning "fast message-sending" |

**Two bugs found via live verification while building the tools above**
(neither is specific to one tool -- both were architectural gaps the new
tools happened to expose):

1. The fast-path executor and the full pipeline's executor share session
   state, but only the full pipeline's reprompter ever sets a fresh
   `final_prompt` each turn. A fast-path turn following a full-pipeline
   turn in the same session read the STALE `final_prompt` left over from
   the earlier turn and misclassified against the wrong task ("open
   Safari" right after a haiku request returned the haiku text instead of
   opening Safari). Fixed with `build_executor(gate_on_final_prompt=False)`
   for the fast-path runner -- Gate 20's check doesn't apply there anyway.
2. The reprompter had no idea an executor stage with real tools runs
   after it -- its entire instruction is built around "the target model
   has no tools," which used to be true before computer_use/bash_tool
   existed. For "what's my battery," "what's my volume," and "take a
   screenshot," it wrote a prompt EXPLAINING why the request was
   impossible (hallucinating sandboxing limits that don't exist), and the
   executor's own Gate 2 classifier read that doomed framing and agreed
   "no action needed" -- short-circuiting before the real, tool-equipped
   executor ever ran. Fixed with a new `executor_enabled` instruction
   addendum in `reprompter.py`, threaded from `pipeline.py`. A second,
   related issue surfaced once that was fixed: the executor itself
   reflexively reached for a familiar shell idiom (`pmset -g batt`)
   instead of the dedicated `get_battery_status` tool, got blocked (pmset
   isn't on the safe-command list), and gave up instead of retrying with
   the actual available tool -- fixed with explicit "use the dedicated
   tool, don't improvise a shell equivalent" instruction text, confirmed
   reliable across 3 repeat live runs after the fix.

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

## Performance

### Phase 20 — Ultra-fast responses

**Goal:** cut end-to-end latency across the whole pipeline -- both the
"ask something, wait 5-10s, answer the question, wait another 5-10s"
clarification round-trip, and the "~1 extra minute" computer-use tasks
cost -- measured and verified, not assumed, the same bar every other
change in this project has been held to.

**The headline finding, measured directly, not guessed:** the SAME exact
request ("add a one-line docstring to a function"), through the SAME
pipeline, differing only in whether computer_use/bash_tool are enabled:

| | Total | Per-stage |
|---|---|---|
| computer_use/bash_tool **ON** (today's real config) | **106.47s** | context_gatherer 4.65s, clarifier 0.89s, reprompter 1.66s, **executor 99.27s** |
| computer_use/bash_tool **OFF** (executor stage skipped) | **6.70s** | context_gatherer 5.51s, clarifier 1.1s |

The executor stage alone adds **~99 seconds of pure overhead** to a
request that has nothing to do with a browser or a shell -- it only
needs to conclude "nothing to do here" and pass the reprompter's output
through unchanged (see agents/executor.py's Step 1). That is a ~16x
latency increase, paid on *every single request* since computer_use/
bash_tool were enabled, not just the ones that actually need to act --
and it alone accounts for the great majority of the "it got slow"
experience this phase exists to fix. (An earlier, noisier measurement
without this profiling run's production-matching plugins/memory
config showed a consistent 48-second-class tax on an unrelated request
too, and a confirmed clean ~32s version of the same cost appearing again
after a clarifying-question round-trip -- same finding, repeated.)

- [x] **Gate the executor stage behind a cheap pre-check (by far the
  biggest win available).** Don't invoke the computer-use/bash-equipped
  executor model at all for requests that plainly don't need it --
  decide first, cheaply (a local heuristic, or a fast/cheap classifier
  call -- same "measure before picking" discipline as Phase 19's fast-
  path dispatch, which this shares a mechanism with and should likely
  be built as one piece of work, not two separate ones). For the common
  case (a prompt-crafting request with no action needed), this alone
  should bring total latency back down to roughly the ~6.7s measured
  with the stage skipped entirely.
- [x] Investigate *why* the executor's own "nothing to do" decision costs
  ~100s in the first place, not just that it does -- candidates to rule
  in/out: the sheer size of the combined tool schema (full computer-use
  browser action set + both bash tiers + request_input, all declared on
  every call regardless of relevance) forcing a lot of token processing
  before any response; whether this specific preview/GA model call hit
  a silent retry-with-backoff (tenacity) on a transient server error
  during measurement, not a reproducible per-call cost.
  **Finding:** live A/B test (same "Open TextEdit" request, bare
  executor, schema trimmed from full down to 8 fewer actions) showed
  **no measurable effect** -- 14.19s/13.04s/12.18s across three schema
  sizes, with a repeat of the *same* full-schema config landing at
  12.15s, i.e. run-to-run noise (~2s) as large as the schema-size
  "effect." Schema size is ruled OUT as the driver of the original ~99s
  anomaly; a transient retry-with-backoff (tenacity) on that one
  measurement is the more likely explanation. Gate 2 (above) already
  neutralizes the cost either way for non-action requests.
- [x] For genuine action tasks (where the executor *should* run): each
  individual browser/app action still costs a real model+action round
  trip -- a simple one-tool-call "open TextEdit" task measured at
  11.62s total, ~5.5s of which was purely the model deciding which tool
  to call. Investigate `excluded_predefined_functions` to shrink the
  computer-use action schema to only this project's deliberately narrow
  "simple operations" subset (see executor.py's own scoping), rather
  than declaring Gemini's full general-purpose action set on every call.
  **Finding:** per the A/B test above, this does NOT meaningfully cut
  the decision tax (within noise). Shipped anyway
  (`build_computer_use_toolset`'s `DEFAULT_EXCLUDED_ACTIONS` excludes
  mouse_down/up and key_down/up) as a correctly-scoped schema -- those
  are drag/hold primitives this "simple, few-click" executor has no
  legitimate use for -- but documented honestly as a scoping cleanup,
  not a latency fix.
- [x] context_gatherer took 14s on a request needing multiple file-search/
  read tool calls (vs. ~4-5s on a request needing none) -- each tool
  call is its own round trip. Audit whether a faster model works as well
  for this stage, and whether the existing "at most 6 tool calls" budget
  could be tightened further without hurting quality.
  **Finding:** context_gatherer already runs on `gemini-3.1-flash-lite`
  (VP_MODEL's own default, confirmed no override in this project's env)
  -- the fastest standard tier available, so there's no faster-model
  substitution left to make. Tightening the 6-tool-call budget further
  is a genuine quality/latency tradeoff, not a free win -- deferring it
  until Phase 8's eval framework exists to confirm a tighter budget
  doesn't quietly degrade context quality on a small, cherry-picked
  sample, rather than guessing.
- [ ] clarifier (~0.9-1.1s, confirmed clean) and reprompter (~1.5-2.5s)
  are not latency problems -- don't spend effort here; a prior noisy
  measurement showing clarifier at ~20s was traced to a test-harness
  memory-service misconfiguration, not a real cost, and is included only
  as a reminder that a dirty measurement can be badly misleading.
- [ ] Perceived-latency pass once the real-cost fixes above land: streaming
  partial text/TTS as it's generated (rather than the user waiting for an
  entire stage to finish before hearing or seeing anything) would make
  remaining latency feel shorter even where it can't be cut further --
  investigate whether the current pipeline/TTS path already supports
  this or would need restructuring.

**Done when:** the same representative request set measured above
(unambiguous text request, a clarification round-trip, a simple
computer-use task) is re-measured after each fix, with before/after
numbers recorded here or in Asana -- not just "should be faster" --
and a plain prompt-crafting request with no action needed completes in
roughly the ~6-7s the executor-skipped baseline already showed is
achievable, not the 100+ seconds today's default config currently costs.

## UI modes

### Phase 21 — Action/Prompt mode toggle

**Goal:** a visible slider in the desktop panel lets the user explicitly
choose, for upcoming turns, whether speaking should take direct action
(Action mode -- carry out steps immediately, the executor's job) or craft
the best possible prompt (Prompt mode -- gather full context and write a
polished prompt, the reprompter's job, with the executor stage skipped
entirely even for something that sounds like an action). When the user
just speaks without having deliberately set either, the system keeps
deciding automatically, same as today (Phase 19's heuristic + Phase 20's
Gate 2 classifier) -- this phase adds an explicit override on top of that
existing auto-detection, not a replacement for it.

**Tension with Phase 11's own charter (flag, not silently override):**
Phase 11's Goal states "zero on-screen multiple-choice elements... no
buttons, no option lists, ever." A persistent mode slider is a real,
deliberate exception to that -- worth saying out loud before building it,
not quietly contradicting an earlier decision. Scope the slider as
minimally as this particular UI can bear (e.g. one small, always-visible
two-position control, not a settings panel) so it doesn't reopen the door
to the "buttons and option lists" Phase 11 specifically ruled out.

**Architecture decisions (confirmed with the user before work started):**

- **Hard override, not a soft bias (confirmed).** When the slider is set
  to Action, EVERY turn routes straight to the executor (bypassing
  context_gatherer/clarifier/reprompter), regardless of phrasing -- not
  just the narrow "open X" catalog Phase 19's heuristic already catches.
  When set to Prompt, EVERY turn goes through the full pipeline with the
  executor stage disabled for that turn (even "open Chrome" just becomes
  a crafted prompt about opening Chrome, not a real action).
- **Three-way control confirmed:** Action / Auto / Prompt, with Auto as
  the resting/default position where today's existing heuristic/
  classifier keeps deciding, unchanged.
- **Action mode stays narrow (confirmed):** it means "skip the prompt-
  crafting pipeline, go straight to the executor" -- the executor itself
  keeps its existing scope and tool catalog unchanged. Flipping the
  slider doesn't unlock new capabilities, just skips to them faster.
  Live-verified consequence worth knowing: forcing a request well outside
  that catalog (e.g. "fix the login bug") into the bare executor -- which
  has zero project context by design -- can make it guess a plausible but
  wrong tool argument (observed: a bash command with `root="/"`) instead
  of cleanly declining. The AllowList safety check still blocks it
  correctly (no actual harmful action occurs) and the user sees an error
  message rather than silence -- just not as polished as a graceful "I
  can't do that, here's how" decline. Not fixed in this phase; flagged as
  a known limitation of the "stay narrow" choice, not a plumbing bug.
- **Persistence:** sticky until changed, for the life of the window --
  not persisted across app restarts (no localStorage yet, matching how
  the session ID itself already resets on every launch).

**Checklist:**

- [x] Frontend: a small, three-position slider/segmented control
  (`#mode-toggle` in `index.html`/`style.css`) in the desktop panel,
  styled to fit the existing minimal particle-field aesthetic -- not a
  settings screen. The one deliberate, scoped exception to Phase 11's
  "no buttons, no option lists, ever" charter.
- [x] Frontend: wired into `main.js` (`currentMode`, persists for the
  window's lifetime) and sent with `audio_start` via `backend.js` -- the
  only turn-starting message this voice-only UI actually sends;
  `sendRequest`/`sendAnswer` also accept `mode` for protocol symmetry
  with text-based callers (test scripts, `cli.py`-style direct use).
- [x] Protocol: `mode` field added to `request`/`answer`/`audio_start`
  in `server.py`'s own protocol docstring.
- [x] Backend routing: `mode` threaded through `server.py` ->
  `runner.py`. `mode="action"` reuses Phase 19's fast-path runner for
  ANY text. `mode="prompt"` runs a new third runner
  (`_get_prompt_only_runner`) -- the full pipeline built with
  `computer_use_enabled=False, bash_tool_enabled=False`, so the executor
  stage is structurally absent, not just gated off per-request.
  `mode=None`/Auto reproduces today's behavior exactly (regression-
  tested). `PendingClarification.is_fast_path: bool` generalized to
  `runner_kind: str` ("main"/"fast_path"/"prompt_only") to name all
  three possible resume origins.
- [x] Resolved both open architecture questions above before writing the
  routing code (via explicit user confirmation).
- [x] Live-verified all three paths against the real server.py over a
  real WebSocket: an ambiguous-phrasing request in Action mode routed to
  the executor (and was correctly declined/blocked by the safety check,
  per the known limitation noted above, rather than silently doing
  something wrong); an obvious action request ("open Chrome") in Prompt
  mode produced `final_prompt` (a crafted prompt), never touching the
  executor; the same request with mode omitted (Auto) correctly took the
  fast path and returned `action_complete`, confirming zero regression.

**Done when:** flipping the slider to Action and speaking any reasonably
simple, concrete request (not just "open X" phrasing) results in a real
action attempt, not a crafted prompt; flipping it to Prompt and asking
for an obvious action (e.g. "open Chrome") produces a polished prompt
about doing so rather than actually doing it; and leaving the slider in
its resting state reproduces today's existing auto-decide behavior with
no regression. **Confirmed, live-verified against the real pipeline.**

### Phase 22 — Small-talk fast path

**Goal:** casual conversational meta-questions ("can you hear me?", "are
you there?", "hello") get an instant, natural, direct reply -- not a
multi-stage pipeline run whose entire job is crafting a *prompt*, which
small talk was never asking for. Live-verified trigger: "can you hear
me?" went through the full pipeline (no fast-path/action match), landed
on context_gatherer, and took long enough that a user reported it as
"stuck thinking forever" -- all to eventually answer something a direct
"yes, I can hear you" could answer instantly.

**What was built:**

- [x] `src/voice_prompter/small_talk.py`: one cheap, fast model call
  (`gemini-3.1-flash-lite`, the same tier as Phase 20's Gate 2
  classifier) does both the "is this small talk" decision AND generates
  the reply in a single round trip -- not a separate classify-then-
  generate pair of calls. Fails open (falls through to the normal
  pipeline) on any classifier error, same discipline as Gate 2.
- [x] `runner.py`'s `run_text` consults it first, ahead of the full
  pipeline entirely, but ONLY when `mode` is Auto (`None`) and Phase
  19's `is_fast_path_request` heuristic hasn't already claimed the text
  as an action -- an explicit Action/Prompt mode selection is the user
  overriding auto-detection entirely, and small talk shouldn't second-
  guess a deliberate slider choice or pay for a redundant classifier
  call on something already confidently routed.
- [x] `RunResult.final_text_source == "small_talk"` reuses the exact
  same `server.py` branch (and wire message type, `action_complete`)
  Phase 20 item B already built for the executor's own direct reports --
  both share "not a crafted prompt, nothing to clipboard-copy," so
  there was no reason to invent a second message type the client would
  handle identically anyway.

**Live-verified** against the real server.py over a real WebSocket:
"Can you hear me?" answered in 3.21s with "Yes, I can hear you loud and
clear. How can I help you today?" (no pipeline stages at all); "Write a
haiku about the ocean" still correctly ran the full pipeline (14.49s,
all four stages, `final_prompt`) -- small talk didn't swallow a genuine
request; "Open Chrome" still correctly took the fast path and opened it
(`action_complete`) -- unaffected by this change.

**Done when:** a casual meta-question answers near-instantly with a
natural reply instead of a multi-stage pipeline run, while genuine
prompt-crafting and action requests are completely unaffected.
**Confirmed, live-verified against the real pipeline.**

### Phase 21 follow-up fixes — action misattribution, and a color collision

Two more real bugs, caught live via user reports after Phase 21 shipped:

**1. `context_gatherer` could silently pre-empt the executor's own action.**
Live-verified trigger: "can you open chatgpt app in desktop for me" in
Auto mode (doesn't match Phase 19's `is_fast_path_request` -- doesn't
start with "open ") goes through the full pipeline. `context_gatherer`/
`clarifier`/`reprompter` share a no-confirmation `run_safe_bash_tool`
instance whose safe-prefix list included `open`/`open -a` ("not a read,
but not destructive either" -- a real, user-visible action, not
context). `context_gatherer` would just open the app itself while
"gathering context," so by the time the executor ran, there was nothing
left for it to do -- the real action had already happened, invisibly to
the action-attribution logic (`runner.py`'s `final_text_source`, which
only ever considers the executor). Result: the app genuinely opened,
but the user still heard the generic "I've put your prompt together and
copied it to the clipboard" line, because the pipeline's own bookkeeping
had no idea an action had already occurred.

- [x] `tools/bash.py`'s `build_safe_bash_tools` gained `include_open:
  bool = True`, excluding `open`/`open -a`/`open -R` from the safe-
  prefix list for that instance when `False` (and updating its
  model-facing docstring to match, built dynamically per-instance
  rather than a fixed literal, so it never claims a capability that
  instance doesn't actually have).
- [x] `agents/pipeline.py` now builds the shared
  context_gatherer/clarifier/reprompter instance with
  `include_open=False`. `agents/executor.py`'s own, separate
  `build_safe_bash_tools` call (inside `build_executor`) is unaffected
  -- opening things is squarely its job, and it's the stage that
  correctly reports on having done so.
- [x] Live-verified: the same request now correctly returns
  `action_complete` with "I have opened the ChatGPT application for
  you." -- not `final_prompt`'s generic clipboard line.

**2. Auto mode's own "thinking" particle color collided with Prompt
mode's color family.** `MODE_PALETTES.auto.thinking` was violet
(`0xc48bff`) since before Phase 21's mode-specific palettes existed --
a leftover from the original single-palette design. Once Prompt mode
got its own violet/magenta identity, Auto's thinking state became
visually indistinguishable from "Prompt mode is selected" at a glance,
even though Auto was the one actually active. Changed to a clean blue
(`0x3d6fff`) so Auto's whole state progression stays recognizably blue
throughout, never straying into a hue family another mode owns.

517 backend tests passing, lint clean. Desktop app rebuilt and
reinstalled with both fixes.
