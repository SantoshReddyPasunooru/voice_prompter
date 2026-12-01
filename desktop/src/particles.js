// GPU-instanced particle field, visually driven by a single moving "flock"
// center (boids.js) rather than independent per-particle noise or multiple
// separate flock agents. Every particle has a fixed random direction and
// radius-fraction around that one center -- as the center's spread radius
// breathes between tight and wide, the ENTIRE field expands and contracts
// together as one group, and as the center wanders, the whole group moves
// to different places. (An earlier version used 64 independent boids, each
// owning its own cluster -- that read as a scatter of unrelated blobs, not
// one murmuration, confirmed from a screenshot. See boids.js.)
//
// Renders as two layers sharing one geometry: a darker, larger "halo" with
// normal alpha blending, then the bright core with additive blending on
// top. This matters because the window background is transparent (floats
// over arbitrary desktop content) -- additive blending can only brighten,
// never darken, so on a light/busy background it washes out to nearly
// invisible no matter how bright the core color is. The halo pushes the
// background darker first, the same way a drop-shadow makes a bright UI
// element readable on any backdrop; there is no API that lets a
// transparent window sample what's actually behind it, so this is the
// actual fix, not a literal "read the screen's colors" implementation.
//
// Performance history, in order (each one measured live, not assumed):
// 1.2M particles with large additively-blended soft-glow sprites made the
// whole system sluggish -- the real cost was per-particle fragment
// *overdraw*, not particle count. Fixed by clamping point size to 1-3px and
// cutting count to 150k. A later multi-boid version could (rarely) pull
// many flock clusters onto nearly the same point, spiking overdraw the same
// way; this single-group model can't reproduce that failure mode since
// uSpreadRadius is clamped well above zero (see boids.js MIN_SPREAD).
import * as THREE from "three";
import { createFlock } from "./boids.js";

export const PARTICLE_COUNT = 300_000;

// Phase 21 ("UI modes"): one palette per mode slider position, each its
// own internally-consistent idle->listening->thinking->speaking
// progression (richer/darker at idle, brighter toward speaking) --
// "auto" is the ORIGINAL, unchanged palette (the user's own stated
// preference for blue), "action" a warm amber/orange family (energetic,
// "doing"), "prompt" a magenta/hot-pink family (creative, "crafting").
// Prompt was originally a violet family too, but that read as nearly
// identical to "auto"'s own violet "thinking" color on screen --
// shifted to magenta/pink specifically so no mode's palette collides
// with another mode's "thinking" tone. Keyed by the same mode strings
// main.js/server.py already use ("action"/"prompt"), with "auto" for
// the slider's neutral position.
const MODE_PALETTES = {
  auto: {
    idle: new THREE.Color(0x4fa0e8),
    listening: new THREE.Color(0x6fe8ff),
    // Was violet (0xc48bff) in the original pre-mode-toggle design --
    // live-verified bug: that read as near-indistinguishable from
    // Prompt mode's own violet/magenta family at a glance, so a user in
    // Auto mode mid-"thinking" could mistake it for Prompt mode being
    // selected. Auto's whole progression now stays recognizably blue
    // throughout, never straying into the hue family any other mode
    // owns.
    thinking: new THREE.Color(0x3d6fff),
    speaking: new THREE.Color(0xeafcff),
  },
  action: {
    idle: new THREE.Color(0xe8884f),
    listening: new THREE.Color(0xffb86f),
    thinking: new THREE.Color(0xff6f4f),
    speaking: new THREE.Color(0xfff0ea),
  },
  prompt: {
    idle: new THREE.Color(0xe84fc4),
    listening: new THREE.Color(0xffa8e0),
    thinking: new THREE.Color(0xff4f8a),
    speaking: new THREE.Color(0xffeaf5),
  },
};

// Shared by both the halo and core vertex shaders -- position computation
// (flock center + local offset + lobe deformation + wander jitter) is
// identical; only point size and fragment color/blending differ.
const POSITION_CHUNK = /* glsl */ `
  uniform float uTime;
  uniform float uIdle;
  uniform float uListening;
  uniform float uThinking;
  uniform float uSpeaking;
  uniform float uPixelRatio;
  uniform vec3 uCenter;
  uniform float uSpreadRadius;

  attribute vec3 aLocalDir;
  attribute float aLocalRadiusFraction;
  attribute vec3 aSeed;

  varying float vSeed;
  varying float vSpeaking;

  vec4 computeClipPosition() {
    vSeed = aSeed.x;
    vSpeaking = uSpeaking;

    // A sphere scaled equally in every direction is always a sphere, no
    // matter how its radius breathes -- confirmed from a screenshot, it
    // just looked like a perfect circle. "lobe" warps the radius
    // differently depending on direction (via aLocalDir, the particle's
    // fixed direction from center) AND time, so bulges grow and shrink in
    // different places as the group moves -- an irregular, amoeba-like
    // outline instead of a geometric ball. Nearby particles share similar
    // directions, so this reads as a few smooth, shifting lobes, not
    // per-particle noise/fuzz.
    float lobeTime = uTime * 3.0;
    float lobe = 1.0
      + 0.45 * sin(aLocalDir.x * 3.0 + lobeTime * 0.3)
      + 0.4 * sin(aLocalDir.y * 4.0 + lobeTime * 0.25 + 1.3)
      + 0.4 * sin(aLocalDir.z * 5.0 + lobeTime * 0.21 + 2.6)
      + 0.3 * sin((aLocalDir.x + aLocalDir.y) * 6.0 + lobeTime * 0.35 + 4.0);
    lobe = clamp(lobe, 0.25, 1.9);

    vec3 localOffset = aLocalDir * aLocalRadiusFraction * uSpreadRadius * lobe;

    // Small per-particle jitter on top of the group's own motion, purely
    // for organic texture -- the flock center/spread drives the actual
    // grouping/dismantling motion now, not this wander.
    float speed = 3.0 + uListening * 2.0 + uThinking * 1.0 + uSpeaking * 1.0;
    vec3 wander = vec3(
      sin(uTime * speed * (0.6 + aSeed.x * 0.8) + aSeed.x * 23.1),
      sin(uTime * speed * (0.5 + aSeed.y * 0.8) + aSeed.y * 19.7),
      sin(uTime * speed * (0.7 + aSeed.z * 0.8) + aSeed.z * 31.4)
    ) * 0.12;

    vec3 pos = uCenter + localOffset + wander;

    return projectionMatrix * modelViewMatrix * vec4(pos, 1.0);
  }
`;

const CORE_VERTEX_SHADER = /* glsl */ `
  ${POSITION_CHUNK}

  void main() {
    vec4 clipPosition = computeClipPosition();
    gl_Position = clipPosition;

    // Deliberately tiny and hard-clamped -- see the overdraw note above.
    float baseSize = 1.0 + uListening * 0.3 + uSpeaking * 0.4;
    gl_PointSize = clamp(baseSize * uPixelRatio * (8.0 / clipPosition.w), 1.2, 4.0);
  }
`;

const CORE_FRAGMENT_SHADER = /* glsl */ `
  uniform vec3 uColorIdle;
  uniform vec3 uColorListening;
  uniform vec3 uColorThinking;
  uniform vec3 uColorSpeaking;
  uniform float uIdle;
  uniform float uListening;
  uniform float uThinking;
  uniform float uSpeaking;

  varying float vSeed;
  varying float vSpeaking;

  void main() {
    vec2 centered = gl_PointCoord - vec2(0.5);
    float dist = length(centered);
    float alpha = smoothstep(0.5, 0.0, dist);
    if (alpha <= 0.001) discard;

    vec3 color = uColorIdle * uIdle
      + uColorListening * uListening
      + uColorThinking * uThinking
      + uColorSpeaking * uSpeaking;

    // Additive blending means this can safely push well past 1.0 per
    // channel without clipping to a flat white blob -- it just reads as
    // brighter/more saturated where particles overlap.
    float flash = 0.85 + 0.15 * sin(vSeed * 50.0) * vSpeaking;
    float brightness = 2.2;
    gl_FragColor = vec4(color * flash * brightness, alpha);
  }
`;

const HALO_VERTEX_SHADER = /* glsl */ `
  ${POSITION_CHUNK}

  void main() {
    vec4 clipPosition = computeClipPosition();
    gl_Position = clipPosition;

    // Larger than the core -- this is what darkens a wider area behind
    // each particle, not just the same tiny footprint the bright core
    // covers.
    float baseSize = 2.6 + uListening * 0.6 + uSpeaking * 0.8;
    gl_PointSize = clamp(baseSize * uPixelRatio * (8.0 / clipPosition.w), 2.5, 9.0);
  }
`;

const HALO_FRAGMENT_SHADER = /* glsl */ `
  void main() {
    vec2 centered = gl_PointCoord - vec2(0.5);
    float dist = length(centered);
    float alpha = smoothstep(0.5, 0.0, dist);
    if (alpha <= 0.001) discard;

    // Plain dark, normal (non-additive) blending -- this is what can
    // actually darken a light background, which additive blending
    // structurally cannot do.
    gl_FragColor = vec4(0.0, 0.0, 0.0, alpha * 0.55);
  }
`;

function buildGeometry(count) {
  const localDir = new Float32Array(count * 3);
  const localRadiusFraction = new Float32Array(count);
  const seed = new Float32Array(count * 3);
  // THREE.BufferGeometry requires a "position" attribute to exist, even
  // though the vertex shader never reads it (actual position comes from
  // uCenter + aLocalDir * aLocalRadiusFraction * uSpreadRadius) -- left as
  // zeros.
  const positions = new Float32Array(count * 3);

  for (let i = 0; i < count; i++) {
    // Uniform random direction (points on a unit sphere) plus a cube-root
    // radius fraction, so the group fills as a solid, evenly-dense volume
    // at any spread radius rather than bunching toward the center.
    const costheta = Math.random() * 2 - 1;
    const theta = Math.acos(costheta);
    const phi = Math.random() * Math.PI * 2;
    const sinTheta = Math.sin(theta);

    localDir[i * 3 + 0] = sinTheta * Math.cos(phi);
    localDir[i * 3 + 1] = sinTheta * Math.sin(phi);
    localDir[i * 3 + 2] = costheta;
    localRadiusFraction[i] = Math.cbrt(Math.random());

    seed[i * 3 + 0] = Math.random();
    seed[i * 3 + 1] = Math.random();
    seed[i * 3 + 2] = Math.random();
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("aLocalDir", new THREE.BufferAttribute(localDir, 3));
  geometry.setAttribute(
    "aLocalRadiusFraction",
    new THREE.BufferAttribute(localRadiusFraction, 1)
  );
  geometry.setAttribute("aSeed", new THREE.BufferAttribute(seed, 3));
  return geometry;
}

function buildSharedUniforms() {
  return {
    uTime: { value: 0 },
    uIdle: { value: 1 },
    uListening: { value: 0 },
    uThinking: { value: 0 },
    uSpeaking: { value: 0 },
    uPixelRatio: { value: Math.min(window.devicePixelRatio || 1, 2) },
    uCenter: { value: new THREE.Vector3(0, 0, 0) },
    uSpreadRadius: { value: 1.2 },
  };
}

export function createParticleField({ count = PARTICLE_COUNT } = {}) {
  const geometry = buildGeometry(count);
  const flock = createFlock();

  // Separate uniform objects (not shared) -- Three.js materials own and
  // mutate their own uniforms, and the two draws need independent point
  // sizes computed from the same underlying state, not identical GPU state.
  const haloUniforms = buildSharedUniforms();
  const coreUniforms = {
    ...buildSharedUniforms(),
    // Cloned (not the palette's own THREE.Color instances) -- setMode
    // below mutates these in place via .copy(), and must never mutate
    // MODE_PALETTES itself, which every future setMode call reads from.
    uColorIdle: { value: MODE_PALETTES.auto.idle.clone() },
    uColorListening: { value: MODE_PALETTES.auto.listening.clone() },
    uColorThinking: { value: MODE_PALETTES.auto.thinking.clone() },
    uColorSpeaking: { value: MODE_PALETTES.auto.speaking.clone() },
  };

  const haloMaterial = new THREE.ShaderMaterial({
    uniforms: haloUniforms,
    vertexShader: HALO_VERTEX_SHADER,
    fragmentShader: HALO_FRAGMENT_SHADER,
    transparent: true,
    depthWrite: false,
    depthTest: false,
    blending: THREE.NormalBlending,
  });

  const coreMaterial = new THREE.ShaderMaterial({
    uniforms: coreUniforms,
    vertexShader: CORE_VERTEX_SHADER,
    fragmentShader: CORE_FRAGMENT_SHADER,
    transparent: true,
    depthWrite: false,
    depthTest: false,
    blending: THREE.AdditiveBlending,
  });

  const haloPoints = new THREE.Points(geometry, haloMaterial);
  const corePoints = new THREE.Points(geometry, coreMaterial);
  // Halo must draw first so the bright additive core lands on top of the
  // darkened area, not the other way around.
  haloPoints.renderOrder = 0;
  corePoints.renderOrder = 1;

  const group = new THREE.Group();
  // Actual render positions come from uCenter/uSpreadRadius, not the static
  // "position" attribute -- Three's auto-computed bounding sphere would be
  // wrong (it's all zeros), so frustum culling must be disabled rather than
  // risk the whole field being incorrectly culled.
  haloPoints.frustumCulled = false;
  corePoints.frustumCulled = false;
  group.add(haloPoints, corePoints);

  // weights: smoothly-lerped { idle, listening, thinking, speaking } blend,
  // always summing to 1 -- the shaders mix color/motion by these, so state
  // changes glide rather than snap.
  const STATE_KEYS = ["idle", "listening", "thinking", "speaking"];
  const weights = { idle: 1, listening: 0, thinking: 0, speaking: 0 };
  const targets = { idle: 1, listening: 0, thinking: 0, speaking: 0 };

  function setState(state) {
    for (const key of STATE_KEYS) targets[key] = key === state ? 1 : 0;
  }

  // Phase 21 ("UI modes"): which palette the four state colors above
  // currently lerp TOWARD -- mirrors the weights/targets pattern already
  // used for state blending, so a mode switch glides rather than snaps.
  let colorTargets = MODE_PALETTES.auto;

  function setMode(mode) {
    colorTargets = MODE_PALETTES[mode] ?? MODE_PALETTES.auto;
  }

  function update(time, deltaSeconds) {
    const lerpSpeed = Math.min(deltaSeconds * 2.5, 1);
    // STATE_KEYS is a fixed array declared once above -- Object.keys(...)
    // here would allocate a fresh array every single frame for no reason.
    for (const key of STATE_KEYS) {
      weights[key] += (targets[key] - weights[key]) * lerpSpeed;
    }

    coreUniforms.uColorIdle.value.lerp(colorTargets.idle, lerpSpeed);
    coreUniforms.uColorListening.value.lerp(colorTargets.listening, lerpSpeed);
    coreUniforms.uColorThinking.value.lerp(colorTargets.thinking, lerpSpeed);
    coreUniforms.uColorSpeaking.value.lerp(colorTargets.speaking, lerpSpeed);

    // Holding the hotkey (listening) speeds the whole group's wander/breathe
    // cycle up -- the user's actual ask.
    const speedMultiplier =
      1 + weights.listening * 1.4 + weights.thinking * 0.6 + weights.speaking * 0.6;
    flock.update(deltaSeconds, speedMultiplier);

    for (const uniforms of [haloUniforms, coreUniforms]) {
      uniforms.uCenter.value.set(flock.center.x, flock.center.y, flock.center.z);
      uniforms.uSpreadRadius.value = flock.spread;
      uniforms.uTime.value = time;
      uniforms.uIdle.value = weights.idle;
      uniforms.uListening.value = weights.listening;
      uniforms.uThinking.value = weights.thinking;
      uniforms.uSpeaking.value = weights.speaking;
    }
  }

  return { points: group, setState, setMode, update };
}
