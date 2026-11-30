// Plays back the base64 WAV audio server.py sends on "question" and
// "final_prompt" events (tts.py's synthesize_speech output). A Blob +
// <audio> element is all this needs -- the backend already hands back a
// complete WAV file (confirmed via its RIFF header when tts.py was built),
// not raw PCM needing a hand-built header or the Web Audio decode API.

/** Decodes base64 WAV `audio` and plays it. No-op if `audio` is null (TTS
 * failed server-side -- see server.py's docstring on degrading to
 * text-only). Calls `onEnded` once playback finishes, synchronously if
 * there was nothing to play, so callers can always rely on it firing. */
export function playAudioBase64(audio, onEnded) {
  if (!audio) {
    onEnded?.();
    return;
  }

  const binary = atob(audio);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  const blob = new Blob([bytes], { type: "audio/wav" });
  const url = URL.createObjectURL(blob);

  const player = new Audio(url);
  const cleanup = () => {
    URL.revokeObjectURL(url);
    onEnded?.();
  };
  player.addEventListener("ended", cleanup, { once: true });
  player.play().catch((err) => {
    console.error("[playback] failed to play synthesized audio:", err);
    cleanup();
  });
}
