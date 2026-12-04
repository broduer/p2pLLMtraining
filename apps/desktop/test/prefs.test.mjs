/**
 * The desktop userData directory moved from `.../Weft` to `.../P2P-AAI` in the
 * rename, so the first launch copies `prefs.json` forward instead of resetting a
 * user's port, worker command, bandwidth and login settings.
 */
import assert from "node:assert/strict";
import fsp from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";

import { DEFAULT_PREFS, readPrefs, writePrefs } from "../src/prefs.js";

test("prefs: a pre-rename Weft prefs.json is copied forward once", async () => {
  const dir = await fsp.mkdtemp(path.join(os.tmpdir(), "p2paai-prefs-"));
  const file = path.join(dir, "P2P-AAI", "prefs.json");
  const legacy = path.join(dir, "Weft", "prefs.json");
  await fsp.mkdir(path.dirname(legacy), { recursive: true });
  await fsp.writeFile(
    legacy,
    JSON.stringify({ ...DEFAULT_PREFS, port: 8123, worker: "python -m alphaai_pytorch.cli" }),
  );
  try {
    const migrated = readPrefs(file, legacy);
    assert.equal(migrated.port, 8123, "the old port was not copied");
    assert.equal(migrated.worker, "python -m alphaai_pytorch.cli");
    const written = JSON.parse(await fsp.readFile(file, "utf8"));
    assert.equal(written.port, 8123, "the prefs were not written to the new directory");
    assert.equal(readPrefs(file, legacy).port, 8123, "the migrated prefs are not stable");

    // A current file always wins over the old one.
    await fsp.writeFile(file, JSON.stringify({ ...DEFAULT_PREFS, port: 9000 }));
    assert.equal(readPrefs(file, legacy).port, 9000, "old prefs overrode the current file");

    // With neither file, the defaults apply.
    await fsp.rm(file, { force: true });
    await fsp.rm(legacy, { force: true });
    assert.deepEqual(readPrefs(file, legacy), { ...DEFAULT_PREFS });
    writePrefs(file, { ...DEFAULT_PREFS, port: 7000 });
    assert.equal(readPrefs(file, legacy).port, 7000);
  } finally {
    await fsp.rm(dir, { recursive: true, force: true });
  }
});
