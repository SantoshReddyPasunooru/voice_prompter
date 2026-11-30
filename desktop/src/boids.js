// One cohesive group, not many independent flocks. An earlier version used
// 64 separate boid agents, each owning its own particle cluster -- visually
// that read as a scatter of unrelated blobs across the screen, not a single
// murmuration (confirmed from a screenshot). Replaced with a much simpler,
// more correct model: one moving center, and a "spread radius" that breathes
// between tight (merged into one dense group) and wide (spread apart) over
// time, while the whole group wanders to different spots on screen. Every
// particle is a fixed random point within a unit sphere around this single
// center, scaled by the current spread radius -- so the entire particle
// field (PARTICLE_COUNT in particles.js) expands and contracts together,
// as one group.

const CENTER_RANGE = 5.5; // how far the whole group wanders from origin
const MIN_SPREAD = 1.2; // fully "merged" -- one tight, dense group
const MAX_SPREAD = 7.0; // fully "spread" -- loosely scattered
const BASE_SPEED = 3.0; // overall pace, independent of the listening boost below

export function createFlock() {
  let elapsed = 0;
  const center = { x: 0, y: 0, z: 0 };
  let spread = MIN_SPREAD;

  function update(deltaSeconds, speedMultiplier = 1) {
    elapsed += deltaSeconds * speedMultiplier * BASE_SPEED;

    // Lissajous-style wander: smooth, never repeats exactly, covers a wide
    // area rather than idling near the center.
    center.x =
      CENTER_RANGE * (0.6 * Math.sin(elapsed * 0.09) + 0.4 * Math.sin(elapsed * 0.231 + 1.3));
    center.y =
      CENTER_RANGE * (0.5 * Math.sin(elapsed * 0.071 + 0.6) + 0.5 * Math.sin(elapsed * 0.17 + 2.1));
    center.z =
      CENTER_RANGE * (0.6 * Math.sin(elapsed * 0.083 + 2.4) + 0.4 * Math.sin(elapsed * 0.19 + 0.4));

    // Breathing spread: sum of two decorrelated waves (not one clean pulse)
    // so "spread, then merge, then spread again" doesn't feel metronomic.
    const t = (Math.sin(elapsed * 0.1) + Math.sin(elapsed * 0.23 + 1.7) * 0.6 + 1.6) / 3.2; // ~0..1
    spread = MIN_SPREAD + Math.max(0, Math.min(1, t)) * (MAX_SPREAD - MIN_SPREAD);
  }

  return {
    center,
    get spread() {
      return spread;
    },
    update,
  };
}
