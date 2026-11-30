// AudioWorkletProcessor running on the audio rendering thread -- batches
// the raw Float32 samples Web Audio hands us into SAMPLES_PER_CHUNK-sample
// Int16 PCM chunks and posts each one back to the main thread via the
// port, matching the 100ms chunking audio/recorder.py's AudioRecorder
// already uses for the CLI's own microphone capture (CHUNK_MS = 100).
//
// The AudioContext this runs under is created with sampleRate: 16000
// (see mic.js) -- Web Audio resamples the mic's native rate to that for
// us, so this never has to do its own resampling, just batching + the
// float->int16 conversion speech/live_transcriber.py expects.

const SAMPLE_RATE_HZ = 16000;
const CHUNK_MS = 100;
const SAMPLES_PER_CHUNK = (SAMPLE_RATE_HZ * CHUNK_MS) / 1000;

class MicCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._buffer = [];
  }

  process(inputs) {
    const channel = inputs[0]?.[0];
    if (!channel) return true;

    for (let i = 0; i < channel.length; i++) {
      this._buffer.push(channel[i]);
    }

    while (this._buffer.length >= SAMPLES_PER_CHUNK) {
      const samples = this._buffer.splice(0, SAMPLES_PER_CHUNK);
      const pcm16 = new Int16Array(samples.length);
      for (let i = 0; i < samples.length; i++) {
        const clamped = Math.max(-1, Math.min(1, samples[i]));
        pcm16[i] = clamped < 0 ? clamped * 32768 : clamped * 32767;
      }
      this.port.postMessage(pcm16.buffer, [pcm16.buffer]);
    }

    return true; // keep this node alive for the life of the capture
  }
}

registerProcessor("mic-capture-processor", MicCaptureProcessor);
