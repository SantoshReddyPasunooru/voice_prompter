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
