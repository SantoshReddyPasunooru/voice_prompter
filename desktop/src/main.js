import * as THREE from "three";
import { connectToBackend } from "./backend.js";
import { MicrophoneError, startMicCapture } from "./mic.js";
import { createParticleField, PARTICLE_COUNT } from "./particles.js";
import { playAudioBase64 } from "./playback.js";

const stateLabel = document.getElementById("state-label");
const caption = document.getElementById("caption");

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
function setState(state) {
  if (state === currentState) return;
  currentState = state;
  field.setState(state);
  stateLabel.textContent = state;
}

// Test keys for previewing all four states without any backend or the
// global hotkey -- Phase 10's task list explicitly asks for all four states
// to be demonstrable by hand-triggered events, not just idle/listening.
const TEST_KEYS = { i: "idle", l: "listening", t: "thinking", s: "speaking" };

// --- Backend connection (Phase 11/13) ---------------------------------
//
// session_id persists for the life of this window so a clarifying-question
// round-trip and any "like last time" follow-up share the same session,
// matching how the CLI's --session flag works.
const sessionId = crypto.randomUUID();
let awaitingAnswer = false;
let backendConnected = false;

const backend = connectToBackend({
  onConnectionChange: (connected) => {
    backendConnected = connected;
    if (!connected) caption.textContent = "backend disconnected -- reconnecting...";
    else if (caption.textContent === "backend disconnected -- reconnecting...") {
      caption.textContent = "";
    }
  },
  onEvent: (message) => {
    switch (message.type) {
      case "thinking":
        setState("thinking");
        caption.textContent = "";
        break;
      case "question":
        caption.textContent = message.text;
        awaitingAnswer = true;
        setState("speaking");
        playAudioBase64(message.audio, () => setState("idle"));
        break;
      case "final_prompt":
        caption.textContent = message.text;
        awaitingAnswer = false;
        navigator.clipboard
          .writeText(message.text)
          .catch((err) => console.error("[backend] clipboard write failed:", err));
        setState("speaking");
        playAudioBase64(message.audio, () => setState("idle"));
        break;
      case "error":
        setState("idle");
        caption.textContent = `Error: ${message.message}`;
        awaitingAnswer = false;
        break;
      default:
        console.warn("[backend] unknown event type:", message.type);
    }
  },
});

window.addEventListener("keydown", (event) => {
  const state = TEST_KEYS[event.key.toLowerCase()];
  if (state) setState(state);
});

// --- Real push-to-talk: hold to speak, release to send -------------------
//
// micCapturePromise doubles as both "are we capturing" and a way for a
// same-tick hotkey release to wait on an in-flight mic start instead of
// racing it -- getUserMedia's permission prompt (first use) can take long
// enough that a quick tap's "up" event arrives before "down"'s await
// resolves, and without this, that capture would be orphaned (never
// stopped, audio_end never sent).
let micCapturePromise = null;

window.voicePrompter?.onHotkey(async ({ state }) => {
  if (state === "down") {
    if (micCapturePromise) return; // already capturing -- shouldn't happen, but don't double-start
    setState("listening");
    caption.textContent = "";
    micCapturePromise = startMicCapture((chunk) => backend.sendAudioChunk(chunk, sessionId));
    try {
      await micCapturePromise;
    } catch (err) {
      console.error("[mic] failed to start capture:", err);
      caption.textContent = err instanceof MicrophoneError ? err.message : "Microphone error.";
      setState("idle");
      micCapturePromise = null;
      return;
    }
    backend.sendAudioStart(sessionId);
    return;
  }

  // state === "up"
  if (!micCapturePromise) return;
  const promise = micCapturePromise;
  micCapturePromise = null;
  let stopCapture;
  try {
    stopCapture = await promise;
  } catch {
    return; // capture never started -- already reported above, nothing to stop
  }
  await stopCapture();
  backend.sendAudioEnd(sessionId);
  setState("thinking");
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
