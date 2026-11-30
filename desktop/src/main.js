import * as THREE from "three";
import { createParticleField, PARTICLE_COUNT } from "./particles.js";

const stateLabel = document.getElementById("state-label");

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
window.addEventListener("keydown", (event) => {
  const state = TEST_KEYS[event.key.toLowerCase()];
  if (state) setState(state);
});

// Real global push-to-talk: held -> listening, released -> idle. (Thinking
// and speaking only make sense once a backend turn is actually running --
// Phase 11/13 wire those transitions for real; for now they're reachable
// only via the test keys above.)
window.voicePrompter?.onHotkey(({ state }) => {
  setState(state === "down" ? "listening" : "idle");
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
      `[perf] ${fps} fps @ ${PARTICLE_COUNT} particles, state=${currentState}, heap=${heapMB}MB`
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
