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

const SAMPLE_RATE_HZ = 16000;

export class MicrophoneError extends Error {}

/** Starts capturing mic audio, calling onChunk(arrayBuffer) for every
 * ~100ms of 16kHz mono PCM16. Returns a stop() function that releases
 * the mic and tears down the audio graph -- call it exactly once, on
 * hotkey release. */
export async function startMicCapture(onChunk) {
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
  node.port.onmessage = (event) => onChunk(event.data);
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
