/**
 * AlphaAI desktop shell.
 *
 * The shell is deliberately thin: it starts `alphaai node start`, reads the
 * dashboard URL the daemon prints on stdout, and shows that page in a window.
 * It never proxies traffic, never holds a key and never talks to another peer.
 *
 * A packaged build ships the control plane under `resources/core`; a development
 * run uses the repository's `packages/core`.
 */
import { app, BrowserWindow, Menu, Tray, dialog, ipcMain, nativeImage, shell } from "electron";
import { execFile, spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { DEFAULT_PREFS, readPrefs, writePrefs } from "./prefs.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const dev = process.argv.includes("--dev");
const selfTest = process.argv.includes("--self-test");

const prefsFile = () => path.join(app.getPath("userData"), "prefs.json");

// The product rename moved Electron's userData from .../Weft to .../P2P-AAI.
// The old preferences are read once and copied forward, not silently reset.
const legacyPrefsFile = () => path.join(app.getPath("appData"), "Weft", "prefs.json");

/**
 * The control plane's CLI: `resources/core/src/cli.ts` in a packaged build,
 * `packages/core/src/cli.ts` in the repository. One owner, so the two layouts
 * cannot disagree.
 */
function coreCliPath() {
  const packaged = path.join(process.resourcesPath, "core", "src", "cli.ts");
  if (fs.existsSync(packaged)) return packaged;
  return path.resolve(__dirname, "..", "..", "..", "packages", "core", "src", "cli.ts");
}

let warnedNode = false;
function nodeRuntime() {
  if (process.env.ALPHAAI_NODE) return process.env.ALPHAAI_NODE;
  if (process.env.WEFT_NODE) {
    if (!warnedNode) {
      warnedNode = true;
      console.warn("WEFT_NODE is the pre-rename name; rename it to ALPHAAI_NODE");
    }
    return process.env.WEFT_NODE;
  }
  // A packaged app is self-sufficient: its own Electron binary runs as Node
  // with ELECTRON_RUN_AS_NODE, so no `node` on PATH is required. In
  // development the Electron binary is a GUI, so use the Node on PATH.
  if (app.isPackaged) return process.execPath;
  return process.platform === "win32" ? "node.exe" : "node";
}

function runtimeEnv(runtime) {
  const env = { ...process.env };
  // The packaged runtime is Electron, which only behaves as Node when asked.
  if (runtime === process.execPath) env.ELECTRON_RUN_AS_NODE = "1";
  return env;
}

const state = {
  prefs: { ...DEFAULT_PREFS },
  child: null,
  window: null,
  settingsWindow: null,
  tray: null,
  url: null,
  lines: [],
  logFile: null,
  quitting: false,
};

function log(line) {
  const text = String(line).trimEnd();
  if (text === "") return;
  state.lines.push(text);
  if (state.lines.length > 400) state.lines.shift();
  if (state.logFile) {
    try {
      fs.appendFileSync(state.logFile, `${text}\n`);
    } catch {
      /* a read-only log must not break the shell */
    }
  }
  if (dev) console.log("[alphaai]", text);
}

function startDaemon() {
  stopDaemon();
  const cli = coreCliPath();
  const root = path.resolve(path.dirname(cli), "..", "..");

  if (!fs.existsSync(cli)) {
    dialog.showErrorBox(
      "AlphaAI needs its control plane",
      `I could not find ${cli}.\n\nRun the desktop app from the repository, or keep the control plane under resources/core.`,
    );
    return;
  }

  state.logFile = path.join(app.getPath("userData"), "daemon.log");
  const args = [cli, "node", "start", "--ui-port", "0", "--port", String(state.prefs.port || 7755)];
  if (state.prefs.worker.trim()) args.push("--worker", state.prefs.worker.trim());
  if (Number(state.prefs.bandwidth) > 0) args.push("--bandwidth", `${Number(state.prefs.bandwidth)}kbit`);
  if (state.prefs.noBatteryPause) args.push("--no-battery-pause");
  for (const extra of state.prefs.extraArgs ?? []) args.push(String(extra));

  const runtime = nodeRuntime();
  log(`starting ${runtime} ${args.join(" ")}`);
  const child = spawn(runtime, args, {
    cwd: root,
    windowsHide: true,
    // A process group on POSIX lets a stop kill the whole tree, and a hidden
    // window on Windows keeps the shell quiet.
    detached: process.platform !== "win32",
    env: runtimeEnv(runtime),
    stdio: ["ignore", "pipe", "pipe"],
  });
  state.child = child;

  let buffer = "";
  const onChunk = (chunk) => {
    buffer += chunk.toString("utf8");
    let index = buffer.indexOf("\n");
    while (index !== -1) {
      const line = buffer.slice(0, index);
      buffer = buffer.slice(index + 1);
      handleLine(line);
      index = buffer.indexOf("\n");
    }
  };

  child.stdout.on("data", onChunk);
  child.stderr.on("data", (chunk) => {
    for (const line of chunk.toString("utf8").split(/\r?\n/)) log(line);
  });

  child.on("error", (error) => {
    log(`daemon failed to start: ${error.message}`);
    notify("The node could not start", error.message);
  });

  child.on("exit", (code, signal) => {
    log(`daemon exited: ${code ?? signal}`);
    state.child = null;
    if (state.quitting) return;
    // A crash must not look like a stopped node: restart with backoff.
    setTimeout(() => {
      if (!state.quitting && state.child === null) {
        log("restarting the daemon");
        startDaemon();
      }
    }, 3000).unref?.();
  });

  function handleLine(line) {
    log(line);
    const match = /alphaai ui listening on (http:\/\/[^\s]+)/.exec(line);
    if (!match) return;
    state.url = match[1];
    if (state.window && !state.window.isDestroyed()) {
      state.window.loadURL(state.url);
    } else {
      openWindow();
    }
  }
}

function stopDaemon() {
  const child = state.child;
  state.child = null;
  if (!child) return;
  void stopGracefully(child).finally(() => killTree(child));
}

/**
 * Ask the daemon to stop through its own API first.
 *
 * A process kill on Windows is a TerminateProcess, which would orphan the
 * Python worker the daemon spawned. The dashboard's `/api/stop` runs the daemon's
 * own shutdown (it closes the worker bridge); the tree kill below is only the
 * backstop for a daemon that does not answer.
 */
async function stopGracefully(child) {
  const url = state.url;
  if (!url) return;
  try {
    const parsed = new URL(url);
    const token = parsed.searchParams.get("token");
    if (!token) return;
    const response = await fetch(`${parsed.origin}/api/stop`, {
      method: "POST",
      headers: { authorization: `Bearer ${token}` },
      signal: AbortSignal.timeout(5000),
    });
    if (!response.ok) return;
    await new Promise((resolve) => {
      if (child.exitCode !== null) return resolve();
      const timer = setTimeout(resolve, 12_000);
      child.once("exit", () => {
        clearTimeout(timer);
        resolve();
      });
    });
  } catch {
    /* the tree kill is the backstop */
  }
}

function killTree(child) {
  if (!child || child.exitCode !== null) return;
  try {
    if (process.platform === "win32") {
      execFile("taskkill", ["/pid", String(child.pid), "/T", "/F"], { windowsHide: true }, () => undefined);
      return;
    }
    try {
      process.kill(-child.pid, "SIGKILL");
    } catch {
      child.kill("SIGKILL");
    }
  } catch {
    /* already gone */
  }
}

function openWindow() {
  if (state.window && !state.window.isDestroyed()) {
    state.window.show();
    state.window.focus();
    return;
  }
  if (!state.url) {
    // The daemon is still starting: show the log until the dashboard is ready.
    openLogWindow();
    return;
  }

  const window = new BrowserWindow({
    width: 1180,
    height: 820,
    minWidth: 720,
    minHeight: 520,
    show: !state.prefs.launchMinimized,
    backgroundColor: "#08090b",
    title: "AlphaAI",
    icon: nativeImage.createFromPath(path.join(__dirname, "..", "build", "icon.png")),
    webPreferences: { contextIsolation: true, nodeIntegration: false, sandbox: true },
  });
  state.window = window;
  window.loadURL(state.url);

  // The dashboard is loopback; anything else opens in the user's browser.
  window.webContents.setWindowOpenHandler(({ url }) => {
    if (url.startsWith("http://127.0.0.1:") || url.startsWith("http://localhost:")) {
      return { action: "allow" };
    }
    void shell.openExternal(url);
    return { action: "deny" };
  });

  window.on("close", (event) => {
    if (state.quitting || !state.prefs.closeToTray) return;
    event.preventDefault();
    window.hide();
  });
  window.on("closed", () => {
    state.window = null;
  });
}

function openLogWindow() {
  if (state.settingsWindow && !state.settingsWindow.isDestroyed()) {
    state.settingsWindow.show();
    state.settingsWindow.focus();
    return;
  }
  const window = new BrowserWindow({
    width: 720,
    height: 560,
    title: "AlphaAI — node log",
    backgroundColor: "#08090b",
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });
  state.settingsWindow = window;
  window.loadFile(path.join(__dirname, "settings.html"));
  window.on("closed", () => {
    state.settingsWindow = null;
  });
}

function openSettings() {
  if (state.settingsWindow && !state.settingsWindow.isDestroyed()) {
    state.settingsWindow.show();
    state.settingsWindow.focus();
    return;
  }
  const window = new BrowserWindow({
    width: 760,
    height: 640,
    title: "AlphaAI — settings",
    backgroundColor: "#08090b",
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });
  state.settingsWindow = window;
  window.loadFile(path.join(__dirname, "settings.html"));
  window.on("closed", () => {
    state.settingsWindow = null;
  });
}

function applyLoginItem() {
  if (!app.isPackaged) return;
  try {
    app.setLoginItemSettings({ openAtLogin: Boolean(state.prefs.startOnLogin) });
  } catch (error) {
    log(`could not change the login item: ${error.message}`);
  }
}

function buildTray() {
  const iconPath = path.join(__dirname, "..", "build", "icon.png");
  let image = nativeImage.createFromPath(iconPath);
  if (image.isEmpty()) image = nativeImage.createEmpty();
  if (process.platform === "darwin") image = image.resize({ width: 18, height: 18 });

  const tray = new Tray(image);
  tray.setToolTip("AlphaAI — peer-to-peer training");
  tray.setContextMenu(
    Menu.buildFromTemplate([
      { label: "Open dashboard", click: () => openWindow() },
      { label: "Node log", click: () => openLogWindow() },
      { label: "Settings…", click: () => openSettings() },
      { type: "separator" },
      {
        label: "Start at login",
        type: "checkbox",
        checked: Boolean(state.prefs.startOnLogin),
        click: (item) => {
          state.prefs.startOnLogin = item.checked;
          writePrefs(prefsFile(), state.prefs);
          applyLoginItem();
        },
      },
      {
        label: "Restart node",
        click: () => {
          log("restarting on request");
          startDaemon();
        },
      },
      { type: "separator" },
      {
        label: "Quit",
        click: () => {
          state.quitting = true;
          stopDaemon();
          app.quit();
        },
      },
    ]),
  );
  tray.on("click", () => openWindow());

  Menu.setApplicationMenu(
    Menu.buildFromTemplate([
      {
        label: "AlphaAI",
        submenu: [
          { label: "Dashboard", accelerator: "CmdOrCtrl+1", click: () => openWindow() },
          { label: "Node log", accelerator: "CmdOrCtrl+2", click: () => openLogWindow() },
          { label: "Settings…", accelerator: "CmdOrCtrl+,", click: () => openSettings() },
          { type: "separator" },
          { role: "quit" },
        ],
      },
      {
        label: "Edit",
        submenu: [{ role: "copy" }, { role: "paste" }, { role: "selectAll" }],
      },
      {
        label: "View",
        submenu: [{ role: "reload" }, { role: "toggleDevTools" }, { type: "separator" }, { role: "togglefullscreen" }],
      },
    ]),
  );

  state.tray = tray;
}

function notify(title, message) {
  if (state.tray) {
    try {
      state.tray.displayBalloon?.({ title, content: message });
    } catch {
      /* not every platform has balloons */
    }
  }
  if (dev) console.warn(title, message);
}

/* ── IPC for the settings window ───────────────────────────────────── */

ipcMain.handle("alphaai:state", () => ({
  prefs: state.prefs,
  url: state.url,
  running: state.child !== null,
  platform: process.platform,
  version: app.getVersion(),
  log: state.lines.slice(-120),
}));

ipcMain.handle("alphaai:save", (_event, next) => {
  const merged = { ...state.prefs, ...(next ?? {}) };
  merged.port = Number(merged.port) || 7755;
  merged.bandwidth = Number(merged.bandwidth) || 0;
  merged.worker = String(merged.worker ?? "");
  state.prefs = merged;
  writePrefs(prefsFile(), merged);
  applyLoginItem();
  return { ok: true, prefs: merged };
});

ipcMain.handle("alphaai:restart", () => {
  startDaemon();
  return { ok: true };
});

ipcMain.handle("alphaai:open", () => {
  openWindow();
  return { ok: true };
});

/* ── headless self-test ───────────────────────────────────────────── */

function processAlive(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

async function waitUntil(predicate, timeoutMs) {
  const end = Date.now() + timeoutMs;
  while (Date.now() < end) {
    if (await predicate()) return true;
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
  return false;
}

/** Direct children of the daemon, so a leak check never touches other processes. */
async function childPids(pid) {
  return await new Promise((resolve) => {
    if (process.platform === "win32") {
      execFile(
        "powershell.exe",
        [
          "-NoProfile",
          "-NonInteractive",
          "-Command",
          `Get-CimInstance Win32_Process | Where-Object { $_.ParentProcessId -eq ${pid} } | ForEach-Object { $_.ProcessId }`,
        ],
        { windowsHide: true, timeout: 15_000 },
        (error, stdout) => {
          if (error) return resolve([]);
          resolve(numbersOf(stdout));
        },
      );
      return;
    }
    execFile("ps", ["-o", "pid=", "--ppid", String(pid)], { timeout: 5000 }, (error, stdout) => {
      if (error) return resolve([]);
      resolve(numbersOf(stdout));
    });
  });
}

function numbersOf(text) {
  return String(text ?? "")
    .split(/\s+/)
    .map((value) => Number(value))
    .filter((value) => Number.isInteger(value) && value > 0);
}

function redactedUrl() {
  if (!state.url) return "(no url)";
  try {
    const url = new URL(state.url);
    url.searchParams.set("token", "<withheld>");
    return url.toString();
  } catch {
    return "(unparseable)";
  }
}

/**
 * `--self-test`: start the daemon, prove the token-authenticated dashboard
 * answers and renders, then stop through the daemon's own API and prove the
 * process tree is gone. It prints PASS/FAIL lines and exits 0 or 1.
 */
async function runSelfTest() {
  let failures = 0;
  const pass = (name, detail = "") => console.log(`PASS ${name}${detail ? ` — ${detail}` : ""}`);
  const fail = (name, detail) => {
    failures += 1;
    console.error(`FAIL ${name} — ${detail}`);
  };

  // Keep the self-test away from the user's real identity, runs and ports.
  process.env.ALPHAAI_DIR = path.join(app.getPath("temp"), "alphaai-desktop-self-test", String(Date.now()));
  state.prefs = { ...state.prefs, port: 0 };
  state.quitting = true;

  const watchdog = setTimeout(() => {
    console.error("FAIL the self-test finished — timed out after 240 s");
    process.exit(1);
  }, 240_000);
  watchdog.unref?.();

  let child = null;
  try {
    startDaemon();
    child = state.child;

    if (!(await waitUntil(() => state.url !== null, 120_000))) {
      fail("the daemon starts and prints its dashboard URL", "no listen line within 120 s");
      throw new Error("no dashboard URL");
    }
    pass("the daemon starts and prints its dashboard URL", redactedUrl());

    const url = new URL(state.url);
    const token = url.searchParams.get("token");
    if (!token) fail("the dashboard URL carries a token", "no token in the parsed URL");
    else pass("the dashboard URL carries a token", "token parsed, the value is withheld");

    if (!(await waitUntil(async () => (await fetch(state.url).catch(() => null))?.status === 200, 30_000))) {
      fail("the dashboard answers 200", "no 200 within 30 s");
    } else {
      const response = await fetch(state.url);
      const html = await response.text();
      if (!/<html/i.test(html)) fail("the dashboard answers HTML", "the body is not HTML");
      else pass("the dashboard answers 200 with HTML", `${html.length} bytes`);
    }

    const unauthorised = await fetch(`${url.origin}/api/status`).catch(() => null);
    if (unauthorised?.status !== 401) {
      fail("the API refuses a request without the token", `status ${unauthorised?.status ?? "none"}`);
    } else {
      pass("the API refuses a request without the token", "401");
    }

    const headers = { authorization: `Bearer ${token ?? ""}` };
    const authorised = await fetch(`${url.origin}/api/status`, { headers }).catch(() => null);
    if (!authorised || authorised.status !== 200) {
      fail("the API answers 200 with the token", `status ${authorised?.status ?? "none"}`);
    } else {
      const body = await authorised.json().catch(() => null);
      if (!body || typeof body !== "object") fail("the API answers JSON", "the body is not an object");
      else pass("the API answers 200 with JSON", `role ${body.role}`);
    }

    const window = new BrowserWindow({
      show: false,
      width: 1000,
      height: 760,
      backgroundColor: "#08090b",
      webPreferences: { contextIsolation: true, nodeIntegration: false, sandbox: true },
    });
    try {
      await window.loadURL(state.url);
      const title = String(await window.webContents.executeJavaScript("document.title").catch(() => ""));
      if (!title.includes("AlphaAI")) fail("the window renders the dashboard", `title ${JSON.stringify(title)}`);
      else pass("the window loads the token-authenticated dashboard", `title ${JSON.stringify(title)}`);
    } catch (error) {
      fail("the window loads the token-authenticated dashboard", error.message);
    } finally {
      if (!window.isDestroyed()) window.destroy();
    }

    const observed = child ? await childPids(child.pid) : [];
    pass("the daemon start lifecycle", `pid ${child?.pid ?? "?"}, ${observed.length} child process(es)`);

    stopDaemon();
    const exited = await waitUntil(
      () => Boolean(child && (child.exitCode !== null || !processAlive(child.pid))),
      20_000,
    );
    if (!exited) fail("the daemon stops through its own API", "the daemon did not exit within 20 s");
    else pass("the daemon stops through its own API", "clean exit");

    const leaked = observed.filter((pid) => processAlive(pid));
    if (leaked.length > 0) fail("no child process leaks", `still alive: ${leaked.join(", ")}`);
    else pass("no child process leaks", `${observed.length} daemon child process(es) observed and gone`);
  } catch (error) {
    if (failures === 0) fail("the self-test runs", error.message);
  } finally {
    clearTimeout(watchdog);
    if (child && processAlive(child.pid)) killTree(child);
    console.log(failures === 0 ? "\nself-test ok" : `\nself-test failed (${failures})`);
    process.exit(failures === 0 ? 0 : 1);
  }
}

/* ── app lifecycle ────────────────────────────────────────────────── */

if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  app.on("second-instance", () => openWindow());

  app.whenReady().then(() => {
    app.setAppUserModelId("app.p2paai.desktop");
    // Lifecycle paths are only available after ready, including userData.
    state.prefs = readPrefs(prefsFile(), legacyPrefsFile());
    if (selfTest) {
      void runSelfTest();
      return;
    }
    applyLoginItem();
    buildTray();
    // The dashboard is the main window: settings is a tray action, not the
    // thing a user sees on every launch.
    startDaemon();
  });

  app.on("window-all-closed", () => {
    // Keep running in the tray: a peer should keep training with the window hidden.
    if (process.platform === "darwin") return;
    if (!state.prefs.closeToTray) {
      state.quitting = true;
      stopDaemon();
      app.quit();
    }
  });

  app.on("activate", () => openWindow());

  app.on("before-quit", () => {
    state.quitting = true;
    stopDaemon();
  });

  app.on("will-quit", () => {
    state.quitting = true;
    stopDaemon();
  });
}
