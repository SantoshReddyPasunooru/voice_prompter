// Microphone capture for the real push-to-talk flow (the audio bridge,
// roadmap_jarvis_ui.md Phase 11/13). Produces the exact chunk format
// server.py's audio_chunk messages expect: 16kHz mono 16-bit PCM,
// ArrayBuffer per chunk -- matching speech/live_transcriber.py's
// AUDIO_MIME_TYPE on the Python side.
//
// AudioContext({ sampleRate: 16000 }) does the mic's native-rate ->
// 16kHz resampling for us (standard, well-supported Web Audio behavior
// when the context's rate differs from the capture device's) -- the
// worklet (mic-worklet.js) only has to batch and convert to Int16, not
// resample by hand.

// The "?url" suffix forces Vite to emit this as a standalone static asset
// and hand back its URL, instead of trying to bundle it into the main
// chunk as a JS module -- Vite's special new URL(..., import.meta.url)
// asset detection only covers the new Worker() pattern and binary assets
// out of the box, not an AudioWorklet loaded via addModule(). Confirmed
// live: without "?url", the worklet never appeared as a separate output
// file at all, and addModule() had nothing valid to load.
import micWorkletUrl from "./mic-worklet.js?url";
import { SilenceTracker } from "./vad.js";

const SAMPLE_RATE_HZ = 16000;
const CHUNK_MS = 100; // must match mic-worklet.js's own CHUNK_MS

// How long a pause has to be, after the user has said *something*, before
// a hands-free turn (double-tap open, no held key) is considered finished.
const DEFAULT_SILENCE_MS = 5000;
// Hard cap on a single turn's length regardless of speech/silence pattern
// -- covers both "kept talking without a real pause" and "said nothing at
// all after opening" in one safety net, so a stray double-tap or a long
// ramble can't leave the mic capturing indefinitely.
const DEFAULT_MAX_TURN_MS = 45000;

export class MicrophoneError extends Error {}

/** Starts capturing mic audio, calling onChunk(arrayBuffer) for every
 * ~100ms of 16kHz mono PCM16. Returns a stop() function that releases the
 * mic and tears down the audio graph -- call it exactly once.
 *
 * Pass `onSilence` to also auto-end the turn on sustained silence (the
 * hands-free "double-tap to open" flow in main.js) -- it fires at most
 * once, exactly like a hotkey release would, so the caller doesn't also
 * need to call stop() separately. Omit it for push-to-talk, where the
 * held key is the only thing that should end the turn. */
export async function startMicCapture(
  onChunk,
  { onSilence, silenceMs = DEFAULT_SILENCE_MS, maxTurnMs = DEFAULT_MAX_TURN_MS } = {}
) {
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (err) {
    throw new MicrophoneError(`Could not access the microphone: ${err.message}`);
  }

  const audioContext = new AudioContext({ sampleRate: SAMPLE_RATE_HZ });
  try {
    await audioContext.audioWorklet.addModule(micWorkletUrl);
  } catch (err) {
    stream.getTracks().forEach((track) => track.stop());
    await audioContext.close();
    throw new MicrophoneError(`Could not load the audio capture worklet: ${err.message}`);
  }

  const source = audioContext.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(audioContext, "mic-capture-processor");

  const tracker = onSilence ? new SilenceTracker({ chunkMs: CHUNK_MS, silenceMs, maxTurnMs }) : null;
  let silenceFired = false;
  node.port.onmessage = (event) => {
    onChunk(event.data);
    if (tracker && !silenceFired && tracker.update(event.data)) {
      silenceFired = true;
      onSilence();
    }
  };
  // Deliberately not connected to audioContext.destination -- this is
  // capture-only, the mic should never be echoed back out of the speakers.
  source.connect(node);

  let stopped = false;
  return async function stop() {
    if (stopped) return;
    stopped = true;
    node.port.onmessage = null;
    source.disconnect();
    node.disconnect();
    stream.getTracks().forEach((track) => track.stop());
    await audioContext.close();
  };
}
