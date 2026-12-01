// WebSocket client for the local Python backend (server.py, Phase 13).
// Plain browser WebSocket -- no IPC/preload bridging needed, since
// WebSocket is a standard web API available directly in the renderer even
// with contextIsolation/nodeIntegration locked down.
//
// Reconnects automatically: Electron's main process spawns the backend as
// a child process, but its startup isn't synchronized with the renderer's
// page load, so the first connection attempt(s) are expected to fail while
// the Python process is still starting up.

const BACKEND_URL = "ws://127.0.0.1:8765";
const RECONNECT_DELAY_MS = 1000;

// String.fromCharCode(...bytes) blows the call stack on a large buffer --
// chunking keeps this safe for any mic chunk size without needing a
// bigger, slower base64 library for what's a very small conversion.
const BASE64_CHUNK_SIZE = 0x8000;

function arrayBufferToBase64(buffer) {
  const bytes = new Uint8Array(buffer);
  let binary = "";
  for (let i = 0; i < bytes.length; i += BASE64_CHUNK_SIZE) {
    binary += String.fromCharCode(...bytes.subarray(i, i + BASE64_CHUNK_SIZE));
  }
  return btoa(binary);
}

export function connectToBackend({ onEvent, onConnectionChange }) {
  let socket = null;
  let closedByUs = false;

  function connect() {
    socket = new WebSocket(BACKEND_URL);

    socket.addEventListener("open", () => onConnectionChange?.(true));

    socket.addEventListener("message", (event) => {
      try {
        onEvent(JSON.parse(event.data));
      } catch {
        console.error("[backend] failed to parse message:", event.data);
      }
    });

    socket.addEventListener("close", () => {
      onConnectionChange?.(false);
      if (!closedByUs) setTimeout(connect, RECONNECT_DELAY_MS);
    });

    socket.addEventListener("error", () => socket.close());
  }

  connect();

  function send(message) {
    if (socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify(message));
      return true;
    }
    console.warn("[backend] not connected, dropping message:", message);
    return false;
  }

  return {
    // mode (Phase 21, "UI modes"): "action" | "prompt" | null (the
    // slider's neutral "Auto" position) -- see server.py's own protocol
    // docstring. Defaults to null so callers that don't pass one (test
    // scripts talking to this service directly) keep today's behavior.
    sendRequest: (text, sessionId, mode = null) =>
      send({ type: "request", text, session_id: sessionId, mode }),
    sendAnswer: (text, sessionId, mode = null) =>
      send({ type: "answer", text, session_id: sessionId, mode }),
    sendAudioStart: (sessionId, mode = null) =>
      send({ type: "audio_start", session_id: sessionId, mode }),
    sendAudioChunk: (buffer, sessionId) =>
      send({ type: "audio_chunk", audio: arrayBufferToBase64(buffer), session_id: sessionId }),
    sendAudioEnd: (sessionId) => send({ type: "audio_end", session_id: sessionId }),
    sendGreet: (sessionId) => send({ type: "greet", session_id: sessionId }),
    sendCancel: (sessionId) => send({ type: "cancel", session_id: sessionId }),
    close: () => {
      closedByUs = true;
      socket?.close();
    },
  };
}
