// Electron main process. Phase 10: just enough to prove the shell, the
// particle renderer, and a real global hold/release hotkey work together --
// no backend connection yet (that's Phase 11/13).

const { app, BrowserWindow, globalShortcut } = require("electron");
const path = require("node:path");
const util = require("node:util");

// node-global-key-listener's macOS permission-request path depends on the
// deprecated `sudo-prompt` package, which calls util.isObject/util.isFunction
// -- both removed from Node's util module in modern Node (confirmed crashing
// on Node 26 here). Shims for that upstream library's Node-compat bug, not a
// workaround for anything in our own code.
if (typeof util.isObject !== "function") {
  util.isObject = (value) => value !== null && typeof value === "object";
}
if (typeof util.isFunction !== "function") {
  util.isFunction = (value) => typeof value === "function";
}

// node-global-key-listener gives real DOWN/UP events (unlike Electron's own
// globalShortcut, which only fires once per press with no "held" or "release"
// signal) -- needed because the whole point of push-to-talk is knowing when
// the key is released, not just pressed.
const { GlobalKeyboardListener } = require("node-global-key-listener");

// Right Cmd on macOS, matching the existing CLI's default hotkey (cli.py
// --hotkey-name default "cmd_r") so the behavior feels the same across both.
const HOTKEY_NAME = "RIGHT META";

let mainWindow = null;
let keyListener = null;
let hotkeyIsDown = false;

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1280,
    height: 800,
    // transparent needs frame: false too -- a transparent content area
    // under an opaque native title bar looks broken, not like a floating
    // overlay.
    transparent: true,
    backgroundColor: "#00000000",
    frame: false,
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  // Explicit forwarding, not an assumption -- lets renderer console.log
  // (e.g. the FPS counter in main.js) show up directly in this terminal
  // during dev, so performance can be verified from the log instead of a
  // screenshot or the user eyeballing it.
  mainWindow.webContents.on("console-message", (event) => {
    console.log(`[renderer] ${event.message}`);
  });

  // Tried and reverted: moving WebGL content in a transparent BrowserWindow
  // on macOS leaves faint gray "ghost" trails where it used to be -- a
  // known Electron/macOS compositor bug (electron/electron#46352).
  // invalidateShadow(), Electron's own documented fix for exactly this
  // ("use this method to clear these artifacts when performing an
  // animation"), was tried here on a 100ms interval -- but the native
  // window-shadow recompute itself was visibly disruptive at that
  // frequency (confirmed live: flashing, shakiness, felt like hanging),
  // a worse problem than the ghosting it was meant to fix. A smooth app
  // with occasional ghosting beats a janky one without it. If revisited,
  // try a much lower frequency (multiple seconds, not 100ms) as a
  // compromise, or look for a fix that doesn't force a native recompute
  // this often.

  const devServerUrl = process.env.VITE_DEV_SERVER_URL;
  if (devServerUrl) {
    mainWindow.loadURL(devServerUrl);
  } else {
    mainWindow.loadFile(path.join(__dirname, "..", "dist", "index.html"));
  }
}

function startHotkeyListener() {
  keyListener = new GlobalKeyboardListener({
    mac: {
      onError: (code) => console.error("[hotkey] native listener error:", code),
    },
  });

  keyListener.addListener((event) => {
    if (event.name !== HOTKEY_NAME) return;

    if (event.state === "DOWN" && !hotkeyIsDown) {
      hotkeyIsDown = true;
      mainWindow?.webContents.send("voice-prompter:hotkey", { state: "down" });
    } else if (event.state === "UP" && hotkeyIsDown) {
      hotkeyIsDown = false;
      mainWindow?.webContents.send("voice-prompter:hotkey", { state: "up" });
    }
    // Returning nothing (falsy) lets the key event continue to other apps --
    // this is a listener, not a global override, so Cmd-R elsewhere on the
    // system still works normally.
  });
}

app.whenReady().then(() => {
  createWindow();
  startHotkeyListener();
});

app.on("window-all-closed", () => {
  keyListener?.kill();
  if (process.platform !== "darwin") app.quit();
});

app.on("will-quit", () => {
  globalShortcut.unregisterAll();
  keyListener?.kill();
});
