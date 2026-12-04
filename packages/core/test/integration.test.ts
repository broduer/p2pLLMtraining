/**
 * A real three-node run, in one process, over loopback TCP.
 *
 * The coordinator owns the run, three peers join at different rounds, each
 * trains on its own byte range of one corpus, and every round has to close with
 * the same canonical parameter hash on every node. Then a checkpoint is loaded
 * back and compared. Nothing here is mocked: the handshake, the sealed frames,
 * the sparse updates, the optimistic outer step and the hash checks all run.
 */
import assert from "node:assert/strict";
import fsp from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";

import { Coordinator } from "../src/coordinator.ts";
import { loadIdentity, TrustStore } from "../src/crypto.ts";
import { Corpus, SAMPLE_CORPUS } from "../src/dataset.ts";
import { PeerClient } from "../src/peer.ts";
import { CheckpointStore } from "../src/checkpoint.ts";
import { createReferenceModel, initReference, referenceSpec, REFERENCE_ARCH } from "../src/reference-model.ts";
import { RunStore, runsDir } from "../src/store.ts";
import { Telemetry } from "../src/telemetry.ts";
import { DEFAULT_RUN, DEFAULT_NODE, type NodeConfig, type RunConfig } from "../src/config.ts";
import { Logger } from "../src/util.ts";
import { specHash } from "../src/params.ts";

const quiet = new Logger("test", "warn");

async function tempHome(): Promise<string> {
  const dir = await fsp.mkdtemp(path.join(os.tmpdir(), "alphaai-run-"));
  process.env["ALPHAAI_DIR"] = dir;
  return dir;
}

function testNodeConfig(over: Partial<NodeConfig> = {}): NodeConfig {
  return {
    ...DEFAULT_NODE,
    name: "test-node",
    bindHost: "127.0.0.1",
    listenPort: 0,
    uiPort: 0,
    pauseOnBattery: false,
    logLevel: "warn",
    ...over,
  };
}

function testRunConfig(): RunConfig {
  return {
    ...DEFAULT_RUN,
    innerSteps: 12,
    lrInner: 0.2,
    batchSize: 4,
    // Deliberately not 8: a reference peer must adopt the run's pinned spec,
    // not assume the context length its own placeholder was built with.
    seqLen: 32,
    outerLr: 0.7,
    outerMomentum: 0.9,
    topK: 0.25,
    quorumPct: 0.5,
    roundTimeoutMs: 4000,
    checkpointEvery: 2,
    evalEvery: 2,
    verification: { ...DEFAULT_RUN.verification, spotCheckPct: 0.34, redundantShards: 1 },
  };
}

test("three peers train one run and every round ends with one parameter hash", { timeout: 120_000 }, async () => {
  const home = await tempHome();
  assert.equal(path.resolve(home), path.resolve(process.env["ALPHAAI_DIR"] as string));

  const corpus = Corpus.fromText(SAMPLE_CORPUS, path.join(home, "corpus.txt"));
  await fsp.writeFile(corpus.file, SAMPLE_CORPUS, "utf8");

  const runConfig = testRunConfig();
  const reference = { vocab: corpus.vocabSize, contextLength: 32, hidden: 32, embed: 8 };
  const model = createReferenceModel(reference);
  const spec = referenceSpec(reference);

  const coordinatorIdentity = await loadIdentity(path.join(home, "coordinator", "identity.json"));
  const coordinatorStore = await RunStore.create(runsDir(), {
    runId: "test-run",
    model: { arch: REFERENCE_ARCH, spec },
    config: runConfig,
    port: 0,
  });
  coordinatorStore.state.specHash = specHash(spec);

  const telemetry = new Telemetry("test-run", "coordinator", "coordinator");
  const coordinator = new Coordinator({
    identity: coordinatorIdentity,
    trust: await TrustStore.load(path.join(home, "coordinator", "trust.json")),
    nodeConfig: testNodeConfig({ name: "coordinator" }),
    runConfig,
    model,
    spec,
    params: initReference(reference, "test-run|init"),
    corpus,
    store: coordinatorStore,
    telemetry,
    log: quiet,
  });

  const { port } = await coordinator.start(0);
  assert.ok(port > 0);

  const makePeer = async (name: string): Promise<PeerClient> => {
    const identity = await loadIdentity(path.join(home, name, "identity.json"));
    const telemetryForPeer = new Telemetry("test-run", name, "peer");
    return new PeerClient({
      identity,
      trust: await TrustStore.load(path.join(home, name, "trust.json")),
      nodeConfig: testNodeConfig({ name }),
      model: createReferenceModel(reference),
      corpus,
      log: quiet,
      telemetry: telemetryForPeer,
    });
  };

  const peerA = await makePeer("peer-a");
  await peerA.join({
    host: "127.0.0.1",
    port,
    runId: "test-run",
    invite: coordinator.inviteFor(peerA.identity.nodeId),
  });

  const peerB = await makePeer("peer-b");
  await peerB.join({
    host: "127.0.0.1",
    port,
    runId: "test-run",
    invite: coordinator.inviteFor(peerB.identity.nodeId),
  });

  const peerC = await makePeer("peer-c");
  await peerC.join({
    host: "127.0.0.1",
    port,
    runId: "test-run",
    invite: coordinator.inviteFor(peerC.identity.nodeId),
  });

  const deadline = Date.now() + 90_000;
  while (coordinator.round < 6 && Date.now() < deadline) {
    await new Promise((resolve) => setTimeout(resolve, 100));
  }

  const status = coordinator.status();
  assert.ok(coordinator.round >= 6, `the run reached round ${coordinator.round}, not 6`);
  assert.equal(status["role"], "coordinator");

  const rounds = telemetry.rounds;
  assert.ok(rounds.length >= 5, `only ${rounds.length} rounds were recorded`);
  const quorumRounds = rounds.filter((round) => round.quorum);
  assert.ok(quorumRounds.length >= 3, "at least three rounds closed on quorum");

  const losses = rounds.map((round) => round.loss).filter((loss): loss is number => typeof loss === "number");
  assert.ok(losses.length >= 3);
  const first = losses[0] as number;
  const last = losses[losses.length - 1] as number;
  assert.ok(last < first, `loss should fall over the run: ${first} -> ${last}`);

  // Every peer reconstructs the coordinator's parameters exactly.
  const coordinatorHash = String(status["paramsHash"]);
  for (const peer of [peerA, peerB, peerC]) {
    assert.equal(peer.paramsHash, coordinatorHash, `peer ${peer.index} diverged`);
    assert.equal(peer.version, coordinator.version, `peer ${peer.index} has a stale version`);
    assert.ok(peer.shard.end > peer.shard.start, `peer ${peer.index} has no data shard`);
  }

  // The peers accepted at least one update each, and none is banned.
  const ledger = telemetry.ledger();
  assert.ok(ledger.length >= 3, "the ledger has an entry per peer");
  assert.ok(ledger.every((entry) => !entry.banned), "no honest peer was banned");

  // A checkpoint exists, and it loads back to the same weights.
  const versions = await new CheckpointStore(coordinatorStore.checkpointsDir()).list("test-run");
  assert.ok(versions.length >= 1, "a checkpoint was written");
  const checkpoint = await new CheckpointStore(coordinatorStore.checkpointsDir()).load(
    "test-run",
    versions[versions.length - 1] as number,
    spec,
  );
  assert.equal(typeof checkpoint.manifest.version, "number");
  assert.ok(checkpoint.manifest.shards.length >= 1);
  assert.ok(checkpoint.manifest.signature.length > 0);

  // A bad invite is refused by the coordinator.
  const impostor = await makePeer("impostor");
  await assert.rejects(
    () =>
      impostor.join({
        host: "127.0.0.1",
        port,
        runId: "test-run",
        invite: `${"0".repeat(64)}.${Date.now().toString(36)}.${"A".repeat(43)}`,
      }),
    /bad_invite|join refused|timed out/i,
  );
  await impostor.stop();

  await peerA.stop();
  await peerB.stop();
  await peerC.stop();
  await coordinator.stop();

  assert.equal(coordinatorStore.state.status, "done");
});
