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
});
