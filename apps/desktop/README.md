# P2P-AAI (AlphaAI) desktop

A thin Electron shell around the node daemon, branded AlphaAI. It starts `alphaai node start`, reads
the dashboard URL from stdout and shows that page. It never proxies peer traffic
and never holds a key: the control plane in `packages/core` does all of that.

```
src/main.js         main process: spawn the daemon, window, tray, menu, login item, IPC
src/preload.cjs     the four calls the settings page may make
src/settings.html   preferences and the node log
build/gen-icon.mjs  generates build/icon.png with no dependencies
build/entitlements.mac.plist
```

## Run it

```bash
cd apps/desktop
bun install          # electron + electron-builder (dev only)
bun run start        # launches the daemon and the window
bun run self-test    # headless: live daemon, token dashboard, clean stop
```

`self-test` starts the real daemon on a fresh temporary `ALPHAAI_DIR`, verifies the dashboard token
(401 without it, 200 with it, then a hidden window renders the page), stops the node through
`/api/stop`, and asserts no child process is left behind. It prints PASS/FAIL lines and exits
non-zero on failure, so it is usable in CI without a desktop session.

A development run needs Node ≥ 22.18 on `PATH` (set `ALPHAAI_NODE` to a specific binary; a
pre-rename `WEFT_NODE` is still read with a warning) and a checkout of this repository so it can
find `packages/core/src/cli.ts`. A packaged build is self-sufficient: it ships the control plane
under `resources/core` and runs it with its own Electron binary as Node
(`ELECTRON_RUN_AS_NODE=1`, Node 22.22), so it needs no system Node. `ALPHAAI_NODE` still
overrides the runtime when a different Node is wanted.

**Renamed from Weft.** Electron's userData moved from `.../Weft` to `.../P2P-AAI`, so the first
launch copies the old `prefs.json` forward and says so (covered by `bun run test`); the `appId`
also changed, so Windows and macOS see a new application and the old Weft install should be
uninstalled first. A pre-rename `WEFT_NODE` is still read, with one warning.

`release/win-unpacked/P2P-AAI.exe --self-test` is the packaged smoke test (CI runs it on Windows),
so the shipped shell is proven to find `resources/core` and start the daemon, not just packaged.

The installed artifact has one end-to-end smoke, run locally and by CI (`bun run dist:win` first):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File test/install-smoke.ps1 `
  -Installer "release/P2P-AAI Setup 0.1.0.exe"
```

It silently installs the built NSIS artifact into a throwaway prefix, runs the installed
`P2P-AAI.exe --self-test` with no `node` on `PATH`, then trains a coordinator plus two joined
peers through the installed `resources/core` CLI, waits for several committed versions, and runs
`run resume` from the same installed core. It uninstalls the prefix afterwards. It also clears
`ALPHAAI_NODE`/`WEFT_NODE` so an external runtime cannot fake the embedded-Node proof, rejects
an installer older than `packages/core/src` or `apps/desktop/src`, and compares every shipped
`resources/core` file byte for byte with the repository source.

`node test/installed-smoke.mjs "C:/path/to/installed/P2P-AAI"` runs only the training/resume
half against an already-installed copy.

## Installers

```bash
bun run dist         # current platform
bun run dist:win     # NSIS installer (x64, arm64)
bun run dist:mac     # DMG + zip (x64, arm64)
bun run dist:linux   # AppImage (x64, arm64) + deb (x64)
```

Artefacts land in `apps/desktop/release/` (`P2P-AAI Setup 0.1.0.exe` on Windows).
`bun run dist:dir` builds an
unpacked directory for inspection without packaging.

**Signing.** macOS public distribution needs a Developer ID certificate and
notarisation; Windows public distribution needs a code-signing certificate. Both
are the publisher's step: `hardenedRuntime` and the entitlements are configured,
and the GitHub workflow reads `MAC_CSC_LINK`, `WIN_CSC_LINK` and the Apple
notarisation secrets when they exist. Without them, the installers are
development builds — that is the honest status of v0.1.0.

The icon is generated, so the repository holds no binary asset: electron-builder
derives `.ico` and `.icns` from the 512×512 PNG.
