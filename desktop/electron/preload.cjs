// Preload script: the only bridge between the sandboxed renderer and the
// main process. Keeps nodeIntegration off in the renderer (security best
// practice) while still letting the UI react to hotkey events.

const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("voicePrompter", {
  onHotkey: (callback) => {
    const handler = (_event, payload) => callback(payload);
    ipcRenderer.on("voice-prompter:hotkey", handler);
    return () => ipcRenderer.removeListener("voice-prompter:hotkey", handler);
  },
  onOpen: (callback) => {
    const handler = () => callback();
    ipcRenderer.on("voice-prompter:open", handler);
    return () => ipcRenderer.removeListener("voice-prompter:open", handler);
  },
  // Goes through the main process's native clipboard module rather than
  // the renderer's own navigator.clipboard -- the web Clipboard API
  // refuses to write unless the document has focus (NotAllowedError),
  // which this always-visible ambient overlay often won't have (confirmed
  // live: a final prompt delivered while looking at another app silently
  // failed to copy, with nothing but a console.error no one was watching).
  // Electron's clipboard module is a native OS call with no such
  // restriction.
  copyToClipboard: (text) => ipcRenderer.send("voice-prompter:copy", text),
});
