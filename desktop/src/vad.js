// Minimal energy-threshold voice-activity detection for the hands-free
// "double-tap to open" flow (main.js) -- not full WebRTC VAD, just enough
// to tell "the user stopped talking" from "the user is still talking" so
// a turn can end on silence instead of requiring a held key. Deliberately
// simple and heuristic, same spirit as audio/resample.py's linear
// resampling on the Python side: "good enough for voice, not studio
// quality." If real-world mics/environments need better discrimination,
// SPEECH_RMS_THRESHOLD is the one knob to retune.
//
// Pulled out of mic.js as plain functions (no AudioContext/DOM) so the
// classification logic itself can be unit-tested with plain Node against
// synthetic PCM buffers, without needing a browser.

export const SPEECH_RMS_THRESHOLD = 0.02;

/** Root-mean-square energy of a 16-bit PCM chunk, normalized to [0, 1]. */
export function computeRms(pcm16Buffer) {
  const samples = new Int16Array(pcm16Buffer);
  if (samples.length === 0) return 0;
  let sumSquares = 0;
  for (let i = 0; i < samples.length; i++) {
    const normalized = samples[i] / 32768;
    sumSquares += normalized * normalized;
  }
  return Math.sqrt(sumSquares / samples.length);
}

/** Tracks "has the user said anything yet, and how long has it been quiet
 * since" across a sequence of chunks -- a tiny state machine so mic.js
 * doesn't have to hold this logic itself. Silence is only counted *after*
 * the first chunk of real speech, so a user who pauses before starting to
 * talk doesn't get cut off before they've said anything. */
export class SilenceTracker {
  constructor({ chunkMs, silenceMs, maxTurnMs, rmsThreshold = SPEECH_RMS_THRESHOLD } = {}) {
    this.chunkMs = chunkMs;
    this.silenceMs = silenceMs;
    this.maxTurnMs = maxTurnMs;
    this.rmsThreshold = rmsThreshold;
    this.hasSpoken = false;
    this.consecutiveSilenceMs = 0;
    this.elapsedMs = 0;
  }

  /** Feeds one chunk's worth of audio in; returns true the moment the
   * turn should end (either real silence-after-speech, or the hard
   * max-duration safety cap -- see main.js for why both exist). */
  update(pcm16Buffer) {
    this.elapsedMs += this.chunkMs;
    const rms = computeRms(pcm16Buffer);
    if (rms >= this.rmsThreshold) {
      this.hasSpoken = true;
      this.consecutiveSilenceMs = 0;
    } else if (this.hasSpoken) {
      this.consecutiveSilenceMs += this.chunkMs;
    }

    if (this.hasSpoken && this.consecutiveSilenceMs >= this.silenceMs) return true;
    return this.elapsedMs >= this.maxTurnMs;
  }
}
