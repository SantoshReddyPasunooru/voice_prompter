// Electron main process. Phase 10 built the shell, particle renderer, and
// global hotkey. Phase 11/13 add the local Python backend connection: this
// process spawns `voice-prompter-server` as a child process (the same repo,
// one directory up) so `npm run dev` here starts the whole app, not just
// the frontend half of it.

const { app, BrowserWindow, globalShortcut, session, ipcMain, clipboard } = require("electron");
const { spawn } = require("node:child_process");
const fs = require("node:fs");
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

// Left Cmd, double-tapped, summons the app and starts a hands-free
// conversation (greeting + silence-terminated listening, see main.js) --
// deliberately the *other* Cmd key from the push-to-talk hotkey above, so
// the two gestures can never be confused with one key's own down/up pair.
const OPEN_KEY_NAME = "LEFT META";
const DOUBLE_TAP_MAX_INTERVAL_MS = 400; // close to macOS's own double-click speed

let mainWindow = null;
let keyListener = null;
let hotkeyIsDown = false;
let lastOpenKeyDownAt = 0;
let backendProcess = null;

// In dev, `__dirname` is inside the real repo checkout (desktop/electron/),
// so climbing two levels up finds it. Packaged by electron-builder,
// `__dirname` instead points into the app bundle's own Resources/app.asar
// -- nothing meaningful is two levels up from there, since the Python
// backend was never bundled into the app (that's real future work, not
// part of this unsigned-local-build pass). For now the packaged app still
// depends on the actual voice_prompter git checkout existing on disk,
// `uv sync`'d, at this known location -- VP_REPO_ROOT overrides it if
// that's ever not true (a different checkout path, another machine).
const REPO_ROOT = app.isPackaged
  ? process.env.VP_REPO_ROOT || path.join(app.getPath("home"), "Developer", "voice_prompter")
  : path.join(__dirname, "..", "..");

// GUI-launched apps on macOS get launchd's own minimal PATH
// (/usr/bin:/bin:/usr/sbin:/sbin), not the full PATH a login shell builds
// from .zshrc/.zprofile -- confirmed live, `uv` here lives in
// /opt/homebrew/bin, well outside that default. A bare "uv" would spawn
// successfully in dev (started from a terminal that already has the right
// PATH) and then silently fail to even launch once packaged. Resolving an
// absolute path up front removes that platform difference entirely.
function resolveUvPath() {
  const home = app.getPath("home");
  const candidates = [
    "/opt/homebrew/bin/uv",
    "/usr/local/bin/uv",
    path.join(home, ".cargo", "bin", "uv"),
    path.join(home, ".local", "bin", "uv"),
  ];
  const found = candidates.find((candidate) => fs.existsSync(candidate));
  return found || "uv"; // fall back to a plain PATH lookup if none of these match
}

function startBackend() {
  // `uv run` rather than invoking python directly -- matches how the
  // backend is run everywhere else in this repo (tests, the CLI), so it
  // picks up the same locked dependency environment and .env.
  //
  // VP_CLARIFIER_STYLE=voice: the backend reads its settings from the
  // environment at process start (agent.py builds the pipeline at import
  // time), so this has to be set here, before the process exists, not
  // mutated afterward. The desktop app always wants Phase 14's plain
  // spoken-question style; the CLI keeps its own default ("options")
  // untouched, since this only affects this specific child process's
  // environment, not the user's shell.
  //
  // PATH is extended (not just the uv binary resolved by absolute path)
  // as defense in depth -- uv's own internal process launches should see
  // the same common bin directories a real shell would offer, not just
  // whatever launchd gave this GUI app.
  const extraBinDirs = [
    "/opt/homebrew/bin",
    "/usr/local/bin",
    path.join(app.getPath("home"), ".cargo", "bin"),
    path.join(app.getPath("home"), ".local", "bin"),
  ];
  const mergedPath = [...extraBinDirs, ...(process.env.PATH || "").split(path.delimiter)].join(
    path.delimiter
  );

  backendProcess = spawn(resolveUvPath(), ["run", "voice-prompter-server"], {
    cwd: REPO_ROOT,
    env: { ...process.env, PATH: mergedPath, VP_CLARIFIER_STYLE: "voice" },
  });

  // process.stdout/stderr go nowhere retrievable once launched from
  // Finder/`open -a` (no attached terminal) -- confirmed live: a reported
  // "stuck thinking forever" incident had no way to be diagnosed
  // afterward because nothing had captured what the backend actually did.
  // app.getPath("logs") is Electron's own standard per-OS logs directory,
  // keyed by package.json's internal "name" (not productName) --
  // confirmed live at ~/Library/Logs/voice-prompter-desktop/backend.log
  // on macOS. Truncated fresh each launch (this session's log only, not
  // an ever-growing file).
  const backendLogPath = path.join(app.getPath("logs"), "backend.log");
  const backendLogStream = fs.createWriteStream(backendLogPath, { flags: "w" });
  backendLogStream.write(`=== backend started ${new Date().toISOString()} ===\n`);

  backendProcess.stdout.on("data", (data) => {
    process.stdout.write(`[backend] ${data}`);
    backendLogStream.write(data);
  });
  backendProcess.stderr.on("data", (data) => {
    process.stderr.write(`[backend] ${data}`);
    backendLogStream.write(data);
  });
  backendProcess.on("exit", (code) => {
    console.log(`[backend] exited with code ${code}`);
    backendLogStream.write(`=== backend exited with code ${code} ${new Date().toISOString()} ===\n`);
    backendProcess = null;
  });
}

function stopBackend() {
  backendProcess?.kill();
  backendProcess = null;
}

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
      // Confirmed live: Chromium throttles requestAnimationFrame (and the
      // particle field with it, down toward ~0fps) once this window loses
      // focus or becomes occluded -- not just a quirk of scripted testing,
      // a real problem for an ambient overlay that's supposed to keep
      // animating while the user works in a different app. This is
      // Electron's documented switch for exactly that behavior.
      backgroundThrottling: false,
    },
  });

  // Explicit forwarding, not an assumption -- lets renderer console.log
  // (e.g. the FPS counter in main.js) show up directly in this terminal
  // during dev, so performance can be verified from the log instead of a
  // screenshot or the user eyeballing it.
  mainWindow.webContents.on("console-message", (event) => {
    console.log(`[renderer] ${event.message}`);
  });

  // Kept permanently, cheap and useful: these are what ruled out a real
  // renderer crash/hang when the perf log went silent after the backend
  // connected (root cause turned out to be background throttling -- see
  // backgroundThrottling below -- but without these logs that would have
  // looked identical to a genuine crash from the terminal).
  mainWindow.webContents.on("render-process-gone", (_event, details) => {
    console.error("[diag] render-process-gone:", details);
  });
  mainWindow.on("unresponsive", () => {
    console.error("[diag] window became unresponsive");
  });
  mainWindow.on("responsive", () => {
    console.error("[diag] window became responsive again");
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
    if (event.name === HOTKEY_NAME) {
      if (event.state === "DOWN" && !hotkeyIsDown) {
        hotkeyIsDown = true;
        mainWindow?.webContents.send("voice-prompter:hotkey", { state: "down" });
      } else if (event.state === "UP" && hotkeyIsDown) {
        hotkeyIsDown = false;
        mainWindow?.webContents.send("voice-prompter:hotkey", { state: "up" });
      }
      return;
    }

    if (event.name === OPEN_KEY_NAME && event.state === "DOWN") {
      const now = Date.now();
      const isDoubleTap = now - lastOpenKeyDownAt <= DOUBLE_TAP_MAX_INTERVAL_MS;
      lastOpenKeyDownAt = isDoubleTap ? 0 : now; // reset so a 3rd tap isn't a 2nd "double tap"
      if (isDoubleTap) {
        mainWindow?.show();
        mainWindow?.focus();
        mainWindow?.webContents.send("voice-prompter:open");
      }
    }
    // Returning nothing (falsy) lets every key event continue to other apps --
    // these are listeners, not a global override, so Cmd elsewhere on the
    // system still works normally.
  });
}

app.whenReady().then(() => {
  // Electron's own permission layer sits in front of the OS's mic prompt --
  // without explicitly granting "media" here, getUserMedia (mic.js) can be
  // denied before macOS's own TCC dialog ever appears. This app only ever
  // asks for the mic (the audio bridge), so granting just that one kind and
  // denying everything else by default is the tightest handler that still
  // works.
  session.defaultSession.setPermissionRequestHandler((_webContents, permission, callback) => {
    callback(permission === "media");
  });
  // See preload.cjs's copyToClipboard for why this goes through the main
  // process's native clipboard instead of the renderer's own
  // navigator.clipboard.
  ipcMain.on("voice-prompter:copy", (_event, text) => {
    clipboard.writeText(text);
  });
  startBackend();
  createWindow();
  startHotkeyListener();
});

app.on("window-all-closed", () => {
  keyListener?.kill();
  stopBackend();
  if (process.platform !== "darwin") app.quit();
});

app.on("will-quit", () => {
  globalShortcut.unregisterAll();
  keyListener?.kill();
  stopBackend();
});
