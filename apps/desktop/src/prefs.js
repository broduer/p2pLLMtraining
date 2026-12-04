/* Desktop preferences: one module owns the defaults, atomic-ish writes and the
 * one-time copy from the pre-rename `Weft` userData directory, so main.js and
 * the tests use the same behaviour. */
import fs from "node:fs";
import path from "node:path";

export const DEFAULT_PREFS = {
  startOnLogin: false,
  launchMinimized: false,
  closeToTray: true,
  worker: "",
  bandwidth: 0,
  port: 7755,
  noBatteryPause: false,
  extraArgs: [],
};

export function writePrefs(file, prefs) {
  try {
    fs.mkdirSync(path.dirname(file), { recursive: true });
    fs.writeFileSync(file, `${JSON.stringify(prefs, null, 2)}\n`, { mode: 0o600 });
  } catch (error) {
    console.error("could not save preferences", error);
  }
}

export function readPrefs(file, legacyFile) {
  try {
    return { ...DEFAULT_PREFS, ...JSON.parse(fs.readFileSync(file, "utf8")) };
  } catch {
    // Fall through to the pre-rename preferences, if any.
  }
  try {
    if (typeof legacyFile !== "string" || !fs.existsSync(legacyFile)) return { ...DEFAULT_PREFS };
    const prefs = { ...DEFAULT_PREFS, ...JSON.parse(fs.readFileSync(legacyFile, "utf8")) };
    writePrefs(file, prefs);
    console.warn("migrated desktop preferences from the pre-rename Weft directory");
    return prefs;
  } catch {
    return { ...DEFAULT_PREFS };
  }
}
