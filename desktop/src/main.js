import * as THREE from "three";
import { connectToBackend } from "./backend.js";
import { MicrophoneError, startMicCapture } from "./mic.js";
import { createParticleField, PARTICLE_COUNT } from "./particles.js";
import { playAudioBase64, stopPlayback } from "./playback.js";

const stateLabel = document.getElementById("state-label");
const caption = document.getElementById("caption");
const modeToggle = document.getElementById("mode-toggle");

// Phase 21 ("UI modes"): the slider's current position -- "action" |
// "prompt" | null (data-mode="" on the Auto button, the neutral/default
// position). Persists across turns for the life of this window (not
// across app restarts -- no localStorage here yet, matching how
// sessionId itself already resets on every launch).
let currentMode = null;

// Left-to-right visual order, used by the Tab-to-cycle shortcut below.
const MODE_ORDER = ["action", "", "prompt"];
const modeButtons = modeToggle.querySelectorAll("button[data-mode]");

function selectMode(mode) {
  currentMode = mode || null;
  for (const b of modeButtons) {
    b.setAttribute("aria-pressed", String((b.dataset.mode || null) === currentMode));
  }
  // field is defined below (module-level const) -- safe to reference
  // here since this only ever runs after a later click/keypress, well
  // after the whole module has finished its initial evaluation.
  field.setMode(currentMode || "auto");
}

modeToggle.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-mode]");
  if (!button) return;
  selectMode(button.dataset.mode);
});

const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(
  55,
  window.innerWidth / window.innerHeight,
  0.1,
  100
);
camera.position.set(0, 1.5, 16);
camera.lookAt(0, 0, 0);

// antialias is wasted cost here: MSAA samples every point sprite's edges,
// but the fragment shader already draws a soft circular falloff -- hardware
// AA on top of that is pure overhead, not visible improvement.
// alpha: true + a zero-alpha clear color -- combined with the Electron
// window's own transparent:true -- is what actually lets whatever's behind
// the window show through; alpha: false ignores the window's transparency
// entirely and paints an opaque canvas regardless.
// premultipliedAlpha: false -- Three defaults to true, but Chromium's OS
// compositor for a transparent BrowserWindow expects straight (non-
// premultiplied) alpha. The mismatch is what caused the ghosting: old frame
// content wasn't fully replaced where the particle group had just moved
// from, confirmed live from a screenshot showing a lingering gray "shadow."
const renderer = new THREE.WebGLRenderer({
  antialias: false,
  alpha: true,
  premultipliedAlpha: false,
});
// A light dark wash, not full transparency -- keeps the state label and
// hint text readable against any background behind the window, instead of
// relying entirely on whatever happens to be back there. This also covers
// the whole window (the canvas fills it), not just the area near particles.
renderer.setClearColor(0x000000, 0.6);
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
document.body.appendChild(renderer.domElement);

const field = createParticleField();
scene.add(field.points);

let currentState = "idle";

// Connectivity loss is the one status that should keep overriding the
// label through any number of state changes underneath it (field.setState
// still runs, so the particles stay live -- only the *label text* holds
// on "reconnecting" until the connection genuinely comes back). A one-off
// notice (an error, "didn't catch anything") is different: it's a verdict
// on what just happened, not an ongoing condition, so the next real state
// transition should simply overwrite it rather than being blocked by it.
let connectionStatusActive = false;

function setState(state) {
  if (connectionStatusActive) {
    currentState = state;
    field.setState(state);
    return;
  }
  if (state === currentState) return;
  currentState = state;
  field.setState(state);
  clearStatusOverride();
  stateLabel.textContent = state;
}

function clearStatusOverride() {
  stateLabel.classList.remove("warning", "error", "long-text");
}

// Connectivity status ("backend disconnected -- reconnecting") isn't
// conversational content -- it's a property of the app itself, so it
// takes over the state label (pulsing amber) instead of adding a second
// floating line of text elsewhere on screen. Restores the real current
// state once reconnected.
function setConnectionStatus(connected) {
  connectionStatusActive = !connected;
  clearStatusOverride();
  if (!connected) {
    stateLabel.textContent = "reconnecting";
    stateLabel.classList.add("warning");
  } else {
    stateLabel.textContent = currentState;
  }
}

// Short words ("RECONNECTING") read fine at the state label's own wide
// letter-spacing; a full sentence ("could not access the microphone")
// needs it tightened way down to fit without wrapping into a mess --
// same tradeoff #hint already makes for its own, always-long text.
const LONG_STATUS_LABEL_CHARS = 16;

// A warning or error is also a status, not conversational content -- same
// reasoning and same label takeover as setConnectionStatus above, just
// triggered by what just happened rather than by the connection itself.
function setStatusLabel(text, kind) {
  clearStatusOverride();
  stateLabel.textContent = text;
  stateLabel.classList.add(kind);
  if (text.length > LONG_STATUS_LABEL_CHARS) stateLabel.classList.add("long-text");
}

function setCaption(text) {
  caption.textContent = text;
}

// Test keys for previewing all four states without any backend or the
// global hotkey -- Phase 10's task list explicitly asks for all four states
// to be demonstrable by hand-triggered events, not just idle/listening.
const TEST_KEYS = { i: "idle", l: "listening", t: "thinking", s: "speaking" };

// Phase 20 item A (roadmap_jarvis_ui.md, "Performance"): friendly captions
// for each pipeline stage's raw agent name (server.py's "stage" message
// deliberately sends just the name, not display copy -- this mapping is
// the one place that owns it). Swapped in during "thinking" so the user
// sees live progress instead of one static spinner for the whole wait --
// no token-level streaming involved, just an earlier, more specific
// signal than "thinking" alone.
const STAGE_LABELS = {
  context_gatherer: "Reading your files…",
  clarifier: "Thinking of a question…",
  reprompter: "Writing your prompt…",
  executor: "Taking action…",
};

// --- Backend connection (Phase 11/13) ---------------------------------
//
// session_id persists for the life of this window so a clarifying-question
// round-trip and any "like last time" follow-up share the same session,
// matching how the CLI's --session flag works.
const sessionId = crypto.randomUUID();
let awaitingAnswer = false;
let backendConnected = false;

// Once a conversation starts hands-free (double-tap open), it stays
// hands-free through any follow-up clarifying question too -- requiring a
// held key to answer would be a jarring switch back to push-to-talk mid
// conversation. A conversation started by holding the hotkey keeps using
// the hotkey for its own follow-ups, untouched from before this existed.
let continuousConversation = false;

// A spoken turn that transcribes to nothing (e.g. the user never actually
// said anything before the max-turn cap in mic.js fired) never gets a
// "thinking"/"question"/"final_prompt"/"error" reply at all -- the server
// has nothing to say back. Without this, the UI would be stuck showing
// "thinking" forever in that case.
const RESPONSE_TIMEOUT_MS = 30000;
let responseTimeoutId = null;

function clearResponseTimeout() {
  if (responseTimeoutId !== null) {
    clearTimeout(responseTimeoutId);
    responseTimeoutId = null;
  }
}

// Bug found live: Phase 20/21's "stage" progress messages never reset
// this timer, so it was still one flat 30s deadline for the WHOLE turn,
// not "30s since the last sign of life." Prompt mode forces every
// request through the full (slower) pipeline, so a long/complex
// message could genuinely take longer than 30s end to end -- the
// client gave up ("didn't catch anything") while the backend kept
// working, and the LATE response that eventually arrived still drove
// setState(...), sometimes landing on "speaking" right as a fresh turn
// was starting. Re-arming on every "stage" update (not just at
// endTurn) means the deadline is now "30s since the last stage/final
// signal," which should essentially never fire for a turn that's
// genuinely still progressing.
function armResponseTimeout() {
  clearResponseTimeout();
  responseTimeoutId = setTimeout(() => {
    responseTimeoutId = null;
    if (currentState !== "thinking") return; // a real reply already arrived
    continuousConversation = false;
    setState("idle");
    setStatusLabel("didn't catch anything", "warning");
  }, RESPONSE_TIMEOUT_MS);
}

// Escape cancels whatever's in flight, but the pipeline run behind an
// *already-dispatched* "thinking" can't actually be aborted mid-flight
// (no cancellation plumbing in runner.py) -- its eventual reply would
// otherwise arrive late and yank the UI back out of idle right after the
// user explicitly cancelled. This swallows exactly that: every event is
// ignored until the user deliberately starts a *new* turn (beginTurn/
// onOpen below both clear it first), not just the next one, since a
// stray "thinking" plus a later "question"/"final_prompt" could both
// still be in flight when cancel fires.
let sessionCancelled = false;

const backend = connectToBackend({
  onConnectionChange: (connected) => {
    backendConnected = connected;
    setConnectionStatus(connected);
  },
  onEvent: (message) => {
    if (sessionCancelled) return;
    switch (message.type) {
      case "thinking":
        setState("thinking");
        setCaption("");
        break;
      case "stage":
        // Still "thinking" -- just swaps which stage's caption shows.
        // Re-arms the response timeout too: this IS a sign of life from
        // the backend, so the 30s deadline should measure "since the
        // last stage update," not "since the turn started" -- a long
        // multi-stage pipeline run (Prompt mode forces the full chain
        // for every request) can otherwise exceed a flat 30s even
        // though it's genuinely still progressing.
        setCaption(STAGE_LABELS[message.stage] ?? "");
        armResponseTimeout();
        break;
      case "greeting":
        clearResponseTimeout();
        setCaption(message.text);
        setState("speaking");
        playAudioBase64(message.audio, () => beginTurn({ silenceEnabled: true }));
        break;
      case "question":
        clearResponseTimeout();
        setCaption(message.text);
        awaitingAnswer = true;
        setState("speaking");
        playAudioBase64(message.audio, () => {
          setState("idle");
          if (continuousConversation) beginTurn({ silenceEnabled: true });
        });
        break;
      case "final_prompt":
        // Deliberately not shown on screen -- the prompt itself isn't
        // something to read here, just a silent clipboard handoff. The
        // spoken confirmation (message.audio, FINAL_PROMPT_CONFIRMATION
        // in server.py) is the only feedback the user gets that it's done.
        clearResponseTimeout();
        setCaption("");
        awaitingAnswer = false;
        continuousConversation = false;
        window.voicePrompter?.copyToClipboard(message.text);
        setState("speaking");
        playAudioBase64(message.audio, () => setState("idle"));
        break;
      case "action_complete":
        // Phase 20 item B: the executor's own report of a real action it
        // just took ("I've opened TextEdit for you") -- unlike
        // final_prompt, there's nothing prompt-shaped here to clipboard-
        // copy, so this doesn't call copyToClipboard. Caption stays
        // empty too, same as final_prompt -- showing response text live
        // is Plan C's call to make, deliberately not part of this fix.
        clearResponseTimeout();
        setCaption("");
        awaitingAnswer = false;
        continuousConversation = false;
        setState("speaking");
        playAudioBase64(message.audio, () => setState("idle"));
        break;
      case "error":
        clearResponseTimeout();
        setState("idle");
        setStatusLabel(message.message, "error");
        awaitingAnswer = false;
        continuousConversation = false;
        break;
      default:
        console.warn("[backend] unknown event type:", message.type);
    }
  },
});

window.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    cancelSession();
    return;
  }
  // Phase 21: a single Tab press cycles straight to the next mode and
  // applies it immediately -- no separate Enter-to-confirm step, and
  // preventDefault stops the browser's own focus-ring behavior from
  // ever engaging (the buttons are also tabindex="-1" -- see index.html
  // -- so there's no native tab stop left for it to land on anyway).
  if (event.key === "Tab") {
    event.preventDefault();
    const currentIndex = MODE_ORDER.indexOf(currentMode || "");
    const nextIndex = (currentIndex + 1 + MODE_ORDER.length) % MODE_ORDER.length;
    selectMode(MODE_ORDER[nextIndex]);
    return;
  }
  const state = TEST_KEYS[event.key.toLowerCase()];
  if (state) setState(state);
});

// --- Shared turn lifecycle: push-to-talk and hands-free both funnel
// through this -----------------------------------------------------------
//
// micCapturePromise doubles as both "are we capturing" and a way for a
// same-tick "stop" trigger (hotkey release, or mic.js's onSilence) to wait
// on an in-flight mic start instead of racing it -- getUserMedia's
// permission prompt (first use) can take long enough that the stop
// trigger arrives before "start"'s await resolves, and without this, that
// capture would be orphaned (never stopped, audio_end never sent).
let micCapturePromise = null;
let stopCaptureFn = null;

// --- Escape: cancel whatever's in flight and return to a clean idle
// state -----------------------------------------------------------------
function cancelSession() {
  sessionCancelled = true;
  clearResponseTimeout();
  stopPlayback();
  if (micCapturePromise) {
    const promise = micCapturePromise;
    micCapturePromise = null;
    promise.then((stop) => stop()).catch(() => {});
  }
  stopCaptureFn = null;
  backend.sendCancel(sessionId);
  awaitingAnswer = false;
  continuousConversation = false;
  setCaption("");
  setState("idle");
}

async function beginTurn({ silenceEnabled }) {
  if (micCapturePromise) return; // already capturing -- don't double-start
  sessionCancelled = false;
  setState("listening");
  setCaption("");
  micCapturePromise = startMicCapture(
    (chunk) => backend.sendAudioChunk(chunk, sessionId),
    silenceEnabled ? { onSilence: endTurn } : {}
  );
  try {
    stopCaptureFn = await micCapturePromise;
  } catch (err) {
    console.error("[mic] failed to start capture:", err);
    setState("idle");
    setStatusLabel(err instanceof MicrophoneError ? err.message : "microphone error", "error");
    micCapturePromise = null;
    continuousConversation = false;
    return;
  }
  backend.sendAudioStart(sessionId, currentMode);
}

async function endTurn() {
  if (!micCapturePromise) return;
  micCapturePromise = null;
  if (stopCaptureFn) {
    await stopCaptureFn();
    stopCaptureFn = null;
  }
  backend.sendAudioEnd(sessionId);
  setState("thinking");
  armResponseTimeout();
}

// --- Push-to-talk: hold the hotkey to speak, release to send -------------
window.voicePrompter?.onHotkey(({ state }) => {
  if (state === "down") {
    continuousConversation = false;
    beginTurn({ silenceEnabled: false });
  } else {
    endTurn();
  }
});

// --- Double-tap Left Cmd to open: greet, then listen hands-free until
// 5s of silence -----------------------------------------------------------
window.voicePrompter?.onOpen(() => {
  if (micCapturePromise || currentState !== "idle") return; // already mid-conversation
  sessionCancelled = false;
  continuousConversation = true;
  setState("speaking");
  setCaption("");
  backend.sendGreet(sessionId);
});

// Real measurement, not assumption: this is what caught the first attempt's
// 1.2M-particle overdraw problem being invisible from the terminal. Logged
// every 2s so performance can be verified from the dev log (Electron
// forwards renderer console output to the terminal it was launched from)
// without needing a screenshot.
let frameCount = 0;
let fpsWindowStart = performance.now();

const clock = new THREE.Clock();
function renderLoop() {
  const delta = clock.getDelta();
  field.update(clock.elapsedTime, delta);
  scene.rotation.y += delta * 0.02;
  renderer.render(scene, camera);

  frameCount += 1;
  const now = performance.now();
  if (now - fpsWindowStart >= 2000) {
    const fps = (frameCount / ((now - fpsWindowStart) / 1000)).toFixed(1);
    // heapMB, if available (Chromium-only, non-standard performance.memory):
    // checking whether periodic FPS dips correlate with heap growth/GC,
    // rather than assuming -- temporary diagnostic, not a permanent log.
    const heapMB = performance.memory
      ? (performance.memory.usedJSHeapSize / 1048576).toFixed(1)
      : "n/a";
    console.log(
      `[perf] ${fps} fps @ ${PARTICLE_COUNT} particles, state=${currentState}, ` +
        `backend=${backendConnected}, heap=${heapMB}MB`
    );
    frameCount = 0;
    fpsWindowStart = now;
  }

  requestAnimationFrame(renderLoop);
}
renderLoop();

window.addEventListener("resize", () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});
