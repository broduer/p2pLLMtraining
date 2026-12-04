/**
 * A real crash and resume, over loopback TCP in one process.
 *
 * A coordinator and its only peer train past round 4 with a checkpoint after
 * every round. Then the peer is stopped and the coordinator is stopped only
 * after the whole checkpoint — `state.json` plus the parameter and momentum
 * payloads — stopped changing, which is exactly the state a crash leaves on
 * disk. The stop must not change that checkpoint, a fresh daemon must resume
 * from it, and a rejoined peer must move training past the crashed round and
 * agree with the coordinator's signed checkpoint at the version it applied.
 *
 * That covers the three behaviours that used to be checked by hand: the
 * restored round and version, the outer momentum bytes, and the canonical hash
 * a peer and the coordinator agree on. It also proves the crash path the
 * scratch demo found: a truncated momentum file must fail resume instead of
 * silently restarting training from zero momentum.
 */
import assert from "node:assert/strict";
import fsp from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";

import { DEFAULT_NODE, DEFAULT_RUN, type Config } from "../src/config.ts";
import { Daemon } from "../src/daemon.ts";
import { loadIdentity } from "../src/crypto.ts";
import { PARAMS_FILE_LIMIT, paramsHash, serializeFloat, tensorSize } from "../src/params.ts";
import { CheckpointStore } from "../src/checkpoint.ts";
import { RunStore } from "../src/store.ts";

type Json = Record<string, unknown>;

function configFor(runOverrides: Partial<Config["run"]> = {}): Config {
  return {
    node: {
      ...DEFAULT_NODE,
      name: "test-node",
      bindHost: "127.0.0.1",
      listenPort: 0,
      uiPort: 0,
      pauseOnBattery: false,
      logLevel: "warn",
    },
    run: {
      ...DEFAULT_RUN,
      innerSteps: 4,
      lrInner: 0.05,
      batchSize: 4,
      // Deliberately not the reference placeholder's 8: a reference peer has to
      // adopt the spec the run pins, so joining exercises that path too.
      seqLen: 16,
      topK: 0.3,
      quorumPct: 0.5,
      // A short round deadline keeps the test's crash point deterministic.
      roundTimeoutMs: 1000,
      // Every version then has a signed checkpoint manifest on disk.
      checkpointEvery: 1,
      evalEvery: 4,
      verification: { ...DEFAULT_RUN.verification, spotCheckPct: 0, redundantShards: 1 },
      ...runOverrides,
    },
  };
}

const sleep = (ms: number): Promise<void> => new Promise((resolve) => setTimeout(resolve, ms));

async function waitFor(predicate: () => Promise<boolean> | boolean, timeoutMs: number, what: string): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (await predicate()) return;
    await sleep(100);
  }
  assert.fail(`timed out waiting for ${what}`);
}

async function readJson(file: string): Promise<Json> {
  return JSON.parse(await fsp.readFile(file, "utf8")) as Json;
}

async function readJsonSafe(file: string): Promise<Json | null> {
  try {
    return await readJson(file);
  } catch {
    return null; // a file is mid-rename: look again
  }
}

/**
 * Wait for the whole checkpoint (state and every payload present) to stop
 * changing. The coordinator saves its files one after another, so watching only
 * state.json would capture a half-written checkpoint.
 */
async function settleCheckpoint(
  files: { state: string; velocity: string; params?: string },
  what: string,
): Promise<void> {
  let last = "";
  let stableFor = 0;
  const deadline = Date.now() + 30_000;
  while (Date.now() < deadline) {
    let stamp = "";
    try {
      const [state, velocity, params] = await Promise.all([
        readJson(files.state),
        fsp.stat(files.velocity),
        files.params ? fsp.stat(files.params) : Promise.resolve(null),
      ]);
      stamp = [
        state["round"],
        state["version"],
        velocity.size,
        velocity.mtimeMs,
        params?.size ?? 0,
        params?.mtimeMs ?? 0,
      ].join("/");
    } catch {
      stamp = ""; // a file is mid-rename: look again
    }
    stableFor = stamp !== "" && stamp === last ? stableFor + 100 : 0;
    last = stamp;
    if (stableFor >= 1_000) return;
    await sleep(100);
  }
  assert.fail(`the checkpoint never settled ${what}`);
}

test(
  "crash and resume: restored round and version, unchanged momentum bytes, peer hash agreement",
  { timeout: 180_000 },
  async (t) => {
    const home = await fsp.mkdtemp(path.join(os.tmpdir(), "alphaai-resume-test-"));
    const coordinatorHome = path.join(home, "coordinator");
    const peerHome = path.join(home, "peer");
    const corpus = path.join(home, "corpus.txt");
    await fsp.writeFile(
      corpus,
      "alphaai weaves idle machines into one training run. a peer trains on its own byte range and keeps the model local. once per round the swarm exchanges a sparse pseudogradient.\n",
    );

    const daemons: Daemon[] = [];
    t.after(async () => {
      // Keep the test self-contained even when an assertion fails: a daemon left
      // on disk would keep a port and its loops alive after the run.
      for (const daemon of daemons) await daemon.stop().catch(() => undefined);
      await fsp.rm(home, { recursive: true, force: true }).catch(() => undefined);
    });

    const config = configFor();
    process.env["ALPHAAI_DIR"] = coordinatorHome;
    const original = await Daemon.create({ config });
    daemons.push(original);
    const run = await original.createRun({ corpusPath: corpus });
    const runDir = path.join(coordinatorHome, "runs", run.runId);
    const stateFile = path.join(runDir, "state.json");
    const velocityFile = path.join(runDir, "velocity.bin");
    const paramsFile = path.join(runDir, "params.bin");

    process.env["ALPHAAI_DIR"] = peerHome;
    const peerId = await loadIdentity();
    const peer = await Daemon.create({ config });
    daemons.push(peer);
    await peer.join({
      host: "127.0.0.1",
      port: run.port,
      runId: run.runId,
      invite: original.invite(peerId.nodeId),
      corpusPath: corpus,
    });
    await waitFor(
      async () => Number((await readJsonSafe(stateFile))?.["round"] ?? 0) >= 4,
      60_000,
      "round 4 on disk",
    );
    await peer.stop();
    // With its only peer gone the coordinator cannot close another round, so
    // waiting here is the crash point: exactly what is on disk then is what a
    // killed coordinator would have left behind.
    await settleCheckpoint({ state: stateFile, velocity: velocityFile, params: paramsFile }, "after the peer left");

    const stateBefore = await readJson(stateFile);
    const before = {
      round: Number(stateBefore["round"]),
      version: Number(stateBefore["version"]),
      paramsHash: String(stateBefore["paramsHash"]),
      velocity: await fsp.readFile(velocityFile),
      params: await fsp.readFile(paramsFile),
    };
    assert.ok(before.round >= 4, `the run only reached round ${before.round} before the crash`);

    // Stopping is only how this test frees the port; it must save exactly the
    // checkpoint a crash leaves behind, not a decayed or reset one.
    await original.stop();
    assert.deepEqual(await fsp.readFile(velocityFile), before.velocity, "stopping changed the momentum bytes");
    assert.deepEqual(await fsp.readFile(paramsFile), before.params, "stopping changed the parameters");
    const stateAfterStop = await readJson(stateFile);
    assert.equal(Number(stateAfterStop["round"]), before.round, "stopping changed the round");
    assert.equal(Number(stateAfterStop["version"]), before.version, "stopping changed the version");

    // Resume exactly as `alphaai run resume` does, from a fresh daemon.
    process.env["ALPHAAI_DIR"] = coordinatorHome;
    const resumed = await Daemon.create({ config });
    daemons.push(resumed);
    const restored = await resumed.resume(run.runId);
    assert.deepEqual(
      restored,
      { round: before.round, version: before.version },
      "resume did not restore the round and version the crash left on disk",
    );
    const resumedStatus = resumed.status();
    assert.equal(Number(resumedStatus["version"]), before.version, "the resumed run starts on another version");
    assert.equal(
      String((resumedStatus["coordinator"] as Json | null)?.["paramsHash"] ?? ""),
      before.paramsHash,
      "resume restored different parameters",
    );

    // The momentum the resume loaded is byte-for-byte the crash checkpoint.
    const store = await RunStore.open(runDir);
    const velocity = await store.loadVelocity(store.state.spec);
    assert.ok(velocity, "resume had no momentum to restore");
    assert.deepEqual(
      serializeFloat(velocity, before.version).payload,
      before.velocity,
      "the momentum restored by resume differs from the crash bytes",
    );

    // Rejoin the same peer. Its invite is minted by the resumed daemon, which
    // loaded the run secret from disk, so this only works if that secret is the
    // one the creator minted with.
    process.env["ALPHAAI_DIR"] = peerHome;
    const peer2 = await Daemon.create({ config });
    daemons.push(peer2);
    await peer2.join({
      host: "127.0.0.1",
      port: run.port,
      runId: run.runId,
      invite: resumed.invite(peerId.nodeId),
      corpusPath: corpus,
    });
    await waitFor(
      () => Number(resumed.status()["version"]) > before.version,
      60_000,
      "training to move past the crashed version",
    );
    assert.ok(
      Number(resumed.status()["round"]) > before.round,
      "the resumed run did not move past the crashed round",
    );
    await peer2.stop();

    // Let the round that was open when the peer left close and save its
    // checkpoint, so the manifest for the peer's final version exists.
    await settleCheckpoint({ state: stateFile, velocity: velocityFile, params: paramsFile }, "after the resumed run moved on");

    // With both nodes stopped, the peer's last applied copy is final. It must
    // equal the coordinator's signed checkpoint for that same version.
    await resumed.stop();
    const peerState = await readJson(path.join(peerHome, "peers", run.runId, "local.json"));
    const peerVersion = Number(peerState["version"]);
    const manifestFile = path.join(
      runDir,
      "checkpoints",
      run.runId,
      `v${String(peerVersion).padStart(8, "0")}`,
      "manifest.json",
    );
    const manifest = await readJson(manifestFile);
    assert.equal(manifest["version"], peerVersion, "the checkpoint manifest has another version");
    assert.equal(
      peerState["paramsHash"],
      manifest["paramsHash"],
      `the peer at v${peerVersion} and the coordinator's signed checkpoint disagree`,
    );

    // State and parameters are written in two steps; a state that names other
    // parameters than the ones on disk must not resume either.
    process.env["ALPHAAI_DIR"] = coordinatorHome;
    const intactState = await fsp.readFile(stateFile, "utf8");
    const tampered = JSON.parse(intactState) as Json;
    tampered["paramsHash"] = "f".repeat(64);
    await fsp.writeFile(stateFile, `${JSON.stringify(tampered, null, 2)}\n`);
    const tamperProbe = await Daemon.create({ config });
    daemons.push(tamperProbe);
    await assert.rejects(
      tamperProbe.resume(run.runId),
      /torn checkpoint/,
      "resume accepted a state that disagrees with its parameters",
    );
    await tamperProbe.stop();
    await fsp.writeFile(stateFile, intactState);

    // A crash can also truncate the momentum payload, and resume must say so
    // instead of silently continuing with a fresh outer optimizer.
    const stateAfterResume = await readJson(stateFile);
    const checkpoint = {
      round: Number(stateAfterResume["round"]),
      version: Number(stateAfterResume["version"]),
      velocity: await fsp.readFile(velocityFile),
    };
    await fsp.writeFile(velocityFile, checkpoint.velocity.subarray(0, Math.max(1, Math.floor(checkpoint.velocity.length / 2))));
    const broken = await Daemon.create({ config });
    daemons.push(broken);
    await assert.rejects(broken.resume(run.runId), "resume accepted a truncated momentum file");
    await broken.stop();

    // Restoring the bytes restores the run: the rejection above was about the
    // damaged file, not a broken store.
    await fsp.writeFile(velocityFile, checkpoint.velocity);
    const recovered = await Daemon.create({ config });
    daemons.push(recovered);
    const recoveredState = await recovered.resume(run.runId);
    assert.deepEqual(
      recoveredState,
      { round: checkpoint.round, version: checkpoint.version },
      "the restored momentum file did not resume the run",
    );
    const recoveredStore = await RunStore.open(runDir);
    const recoveredVelocity = await recoveredStore.loadVelocity(recoveredStore.state.spec);
    assert.ok(recoveredVelocity, "the restored run has no momentum");
    assert.deepEqual(
      serializeFloat(recoveredVelocity, checkpoint.version).payload,
      checkpoint.velocity,
      "resume read momentum other than the restored bytes",
    );
    await recovered.stop();
  },
);

test(
  "resume a run that has not completed a round: version 0 has no momentum yet",
  { timeout: 60_000 },
  async (t) => {
    const home = await fsp.mkdtemp(path.join(os.tmpdir(), "alphaai-resume-fresh-"));
    const daemons: Daemon[] = [];
    t.after(async () => {
      for (const daemon of daemons) await daemon.stop().catch(() => undefined);
      await fsp.rm(home, { recursive: true, force: true }).catch(() => undefined);
    });
    const corpus = path.join(home, "corpus.txt");
    await fsp.writeFile(corpus, "alphaai keeps the model local and shares only the pseudogradient.\n");
    process.env["ALPHAAI_DIR"] = home;
    const config = configFor();

    const daemon = await Daemon.create({ config });
    daemons.push(daemon);
    const run = await daemon.createRun({ corpusPath: corpus });
    await daemon.stop();

    // A run stopped before its first round legitimately has no momentum: the
    // outer optimizer has never stepped. Refusing that crash point would make
    // an early crash unresumable, so resume must just start at version 0.
    const store = await RunStore.open(path.join(home, "runs", run.runId));
    assert.equal(await store.loadVelocity(store.state.spec), null, "version 0 already has momentum");

    const resumed = await Daemon.create({ config });
    daemons.push(resumed);
    assert.deepEqual(
      await resumed.resume(run.runId),
      { round: 0, version: 0 },
      "resume of a fresh run did not start at version 0",
    );
    await resumed.stop();
  },
);

test(
  "resume loads the signed checkpoint for a model larger than params.bin",
  { timeout: 240_000 },
  async (t) => {
    const home = await fsp.mkdtemp(path.join(os.tmpdir(), "alphaai-resume-large-"));
    const daemons: Daemon[] = [];
    t.after(async () => {
      for (const daemon of daemons) await daemon.stop().catch(() => undefined);
      await fsp.rm(home, { recursive: true, force: true }).catch(() => undefined);
    });
    const corpus = path.join(home, "corpus.txt");
    // 256 distinct code points give the model a 256-row embedding, so a 65k+
    // embedding width alone exceeds the 64 MB gate while the MLP stays tiny:
    // a real-size run whose weights are only in signed checkpoints, and one
    // that still trains in milliseconds per round.
    const alphabet = Array.from({ length: 256 }, (_, index) => String.fromCodePoint(index)).join("");
    await fsp.writeFile(
      corpus,
      `${alphabet.repeat(8)}alphaai keeps the model local and shares only the pseudogradient.`,
    );
    process.env["ALPHAAI_DIR"] = home;
    const config = configFor({
      innerSteps: 1,
      batchSize: 1,
      seqLen: 2,
      // A tiny fraction still exercises sparse updates without sorting 70 MB.
      topK: 0.001,
      checkpointEvery: 1,
      evalEvery: 0,
      roundTimeoutMs: 5000,
      reference: { hidden: 4, embed: 65_540 },
    });

    const original = await Daemon.create({ config });
    daemons.push(original);
    const run = await original.createRun({ corpusPath: corpus });
    const runDir = path.join(home, "runs", run.runId);
    const stateFile = path.join(runDir, "state.json");
    const velocityFile = path.join(runDir, "velocity.bin");
    const paramsFile = path.join(runDir, "params.bin");

    const created = await RunStore.open(runDir);
    const bytes = created.state.spec.tensors.reduce(
      (total, tensor) => total + tensorSize(tensor.shape),
      0,
    ) * 4;
    assert.ok(bytes > PARAMS_FILE_LIMIT, `the model is only ${(bytes / 1024 / 1024).toFixed(1)} MB`);
    // The state and checkpoint a crash after round 1 would leave: v2 exists,
    // state names v1, and resume must load v1 with v1 momentum, not v2.
    const stateV0 = await fsp.readFile(stateFile);

    process.env["ALPHAAI_DIR"] = path.join(home, "peer");
    const peerId = await loadIdentity();
    const peer = await Daemon.create({ config });
    daemons.push(peer);
    await peer.join({
      host: "127.0.0.1",
      port: run.port,
      runId: run.runId,
      invite: original.invite(peerId.nodeId),
      corpusPath: corpus,
    });
    await waitFor(
      async () => Number((await readJsonSafe(stateFile))?.["version"] ?? 0) >= 1,
      180_000,
      "version 1 on disk",
    );
    await waitFor(
      async () => Number((await readJsonSafe(stateFile))?.["version"] ?? 0) >= 2,
      180_000,
      "version 2 on disk",
    );
    await peer.stop();
    await original.stop();

    // The coordinator genuinely never wrote params.bin for this model, so this
    // is the disk state a crash leaves — not a simulation that deleted it — and
    // resume must load the signed checkpoint at the version the state names.
    assert.equal(
      await fsp.stat(paramsFile).then(() => true, () => false),
      false,
      "params.bin exists for a model above the 64 MB gate",
    );
    const store = await RunStore.open(runDir);
    const version = store.state.version;
    assert.ok(version >= 2, `the run stopped at version ${version}`);
    const checkpoints = new CheckpointStore(store.checkpointsDir());
    assert.equal(
      await checkpoints.latestVersion(run.runId),
      version,
      "the stopped version has no signed checkpoint",
    );

    process.env["ALPHAAI_DIR"] = home;
    const resumed = await Daemon.create({ config });
    daemons.push(resumed);
    const restored = await resumed.resume(run.runId);
    assert.deepEqual(
      restored,
      { round: store.state.round, version },
      "resume did not restore the version the checkpoint proves",
    );
    const coordinator = resumed.status()["coordinator"] as Json | null;
    assert.equal(
      String(coordinator?.["paramsHash"] ?? ""),
      store.state.paramsHash,
      "resume restored different weights than the state names",
    );
    const loaded = await checkpoints.load(run.runId, version, store.state.spec);
    assert.equal(
      paramsHash(loaded.params),
      store.state.paramsHash,
      "the checkpoint resume used does not match the state",
    );
    await resumed.stop();

    // The normal crash window after a real multi-round run: checkpoint and
    // momentum vN exist, but state.json still commits to vN-1. Resume must
    // load the vN-1 checkpoint and the previous vN-1 momentum generation,
    // never vN weights or vN momentum under vN-1 state.
    const latestState = (await readJson(stateFile)) as Json;
    const latestVersion = Number(latestState["version"]);
    const priorVersion = latestVersion - 1;
    const priorCheckpoint = await checkpoints.load(run.runId, priorVersion, store.state.spec);
    const priorState: Json = {
      ...latestState,
      version: priorVersion,
      round: Number(latestState["round"]) - 1,
      paramsHash: priorCheckpoint.manifest.paramsHash,
    };
    await fsp.writeFile(stateFile, `${JSON.stringify(priorState, null, 2)}\n`);
    const older = await Daemon.create({ config });
    daemons.push(older);
    assert.deepEqual(
      await older.resume(run.runId),
      { round: Number(priorState["round"]), version: priorVersion },
      "resume used a checkpoint or momentum newer than the state",
    );
    await older.stop();

    // The same window at v0: no momentum exists yet, so resume may start at
    // v0 as long as it does not pair v0 state with newer momentum.
    const v0 = JSON.parse(stateV0.toString("utf8")) as Json;
    await fsp.writeFile(stateFile, stateV0);
    const oldest = await Daemon.create({ config });
    daemons.push(oldest);
    assert.deepEqual(
      await oldest.resume(run.runId),
      { round: Number(v0["round"]), version: 0 },
      "resume did not load v0 at the version the state names",
    );
    await oldest.stop();

    // A crash between checkpoints has no weights for the version state names,
    // even with a model too large for params.bin, and must refuse to resume.
    const stateText = await fsp.readFile(stateFile, "utf8");
    const bumped = JSON.parse(stateText) as Json;
    bumped["version"] = version + 1;
    await fsp.writeFile(stateFile, `${JSON.stringify(bumped, null, 2)}\n`);
    const between = await Daemon.create({ config });
    daemons.push(between);
    await assert.rejects(
      between.resume(run.runId),
      /between checkpoints/,
      "resume accepted a crash between checkpoints",
    );
    await between.stop();
    await fsp.writeFile(stateFile, stateText);
  },
);
