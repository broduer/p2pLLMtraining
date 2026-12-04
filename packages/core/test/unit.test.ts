import assert from "node:assert/strict";
import fsp from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";

import {
  applyErrorFeedback,
  decodeSparse,
  denseOf,
  encodeSparse,
  sparsify,
  updateResidual,
} from "../src/compression.ts";
import {
  CheckpointStore,
  LEGACY_CHECKPOINT_FORMAT,
  signManifest,
  type CheckpointManifest,
  type CheckpointManifestBody,
} from "../src/checkpoint.ts";
import { createReferenceModel, initReference, referenceSpec } from "../src/reference-model.ts";
import { BatchSampler, Corpus, SAMPLE_CORPUS } from "../src/dataset.ts";
import { loadIdentity, verifySignature, createInvite, verifyInvite, deriveSessionKeys, x25519Ephemeral, x25519WithRaw, TrustStore } from "../src/crypto.ts";
import { cloneParams, deserializeFloat, paramsHash, serializeFloat, specHash } from "../src/params.ts";
import { FrameReader, SecureChannel, ProtocolError, encodeFrame, encodeUnsealedJson, decodeUnsealedJson } from "../src/protocol.ts";
import {
  MIN_SNAPSHOT_CHUNK,
  SnapshotAssembler,
  planSnapshot,
} from "../src/snapshot.ts";
import { aggregate } from "../src/aggregation.ts";
import { InnerTrainer, evaluate } from "../src/trainer.ts";
import { ReputationBook } from "../src/reputation.ts";
import { applyEnv, DEFAULT_CONFIG, DEFAULT_RUN } from "../src/config.ts";
import { startUiServer } from "../src/server.ts";
import { RunStore } from "../src/store.ts";
import { Logger, alphaaiHome } from "../src/util.ts";

const tempDir = async (name: string): Promise<string> => {
  const dir = await fsp.mkdtemp(path.join(os.tmpdir(), `alphaai-${name}-`));
  return dir;
};


test("identity: stable, signs and verifies, refuses tampering", async () => {
  const dir = await tempDir("id");
  const file = path.join(dir, "identity.json");
  const first = await loadIdentity(file);
  const second = await loadIdentity(file);
  assert.equal(first.nodeId, second.nodeId);
  assert.match(first.nodeId, /^[0-9a-f]{64}$/);

  const data = Buffer.from("alphaai transcript");
  const signature = first.sign(data);
  assert.equal(verifySignature(first.rawEdPub, data, signature), true);
  assert.equal(verifySignature(first.rawEdPub, Buffer.from("other"), signature), false);

  const other = await loadIdentity(path.join(dir, "other.json"));
  assert.notEqual(other.nodeId, first.nodeId);
});

test("invite: bound to the run and the node, and refuses another node", async () => {
  const secret = Buffer.alloc(32, 7);
  const nodeId = "a".repeat(64);
  const token = createInvite(secret, "run-1", nodeId);
  assert.equal(verifyInvite(secret, token, nodeId).ok, true);
  assert.equal(verifyInvite(secret, token, "b".repeat(64)).ok, false);
  assert.equal(verifyInvite(Buffer.alloc(32, 8), token, nodeId).ok, false);
  assert.equal(verifyInvite(secret, "not.a.token", nodeId).ok, false);
});

test("run store: a reopened store mints invites the creator accepts", async () => {
  const base = await tempDir("store");
  const model = createReferenceModel({ vocab: 8, contextLength: 8, hidden: 16, embed: 4 });
  const store = await RunStore.create(base, {
    model: { arch: model.spec.arch, spec: model.spec },
    config: DEFAULT_RUN,
    port: 0,
  });
  assert.equal(store.secret.length, 32);
  await store.save();

  // The CLI (and `run resume`) reopens the run from disk; it must keep the
  // exact secret the coordinator minted with, or every invite is rejected.
  const reopened = await RunStore.open(path.join(base, store.runId));
  assert.equal(reopened.secret.toString("hex"), store.secret.toString("hex"));
  const nodeId = "c".repeat(64);
  const token = createInvite(reopened.secret, reopened.runId, nodeId);
  assert.equal(verifyInvite(store.secret, token, nodeId).ok, true);
});

test("session keys: both sides agree and the directions differ", () => {
  const a = x25519Ephemeral();
  const b = x25519Ephemeral();
  const transcript = Buffer.concat([a.pub, b.pub, Buffer.from("nonces")]);
  const sharedA = x25519WithRaw(a.priv, b.pub);
  const sharedB = x25519WithRaw(b.priv, a.pub);
  assert.deepEqual(sharedA, sharedB);

  const keysA = deriveSessionKeys(sharedA, transcript);
  const keysB = deriveSessionKeys(sharedB, transcript);
  assert.deepEqual(keysA.c2s, keysB.c2s);
  assert.deepEqual(keysA.s2c, keysB.s2c);
  assert.notDeepEqual(keysA.c2s, keysA.s2c);
});

test("secure channel: round-trips, rejects replays, rejects reflection", () => {
  const a = x25519Ephemeral();
  const b = x25519Ephemeral();
  const transcript = Buffer.concat([a.pub, b.pub]);
  const keysA = deriveSessionKeys(x25519WithRaw(a.priv, b.pub), transcript);
  const keysB = deriveSessionKeys(x25519WithRaw(b.priv, a.pub), transcript);
  const client = new SecureChannel(keysA.c2s, keysA.s2c);
  const server = new SecureChannel(keysB.s2c, keysB.c2s);

  const frame = client.sealJson({ t: "hello", value: 1 });
  const reader = new FrameReader();
  const parsed = reader.push(frame);
  assert.equal(parsed.length, 1);
  const opened = server.open(parsed[0]!.kind, parsed[0]!.payload);
  assert.equal((opened as { t: string }).t, "hello");

  // Replay: the same sequence number is refused.
  assert.throws(() => server.open(parsed[0]!.kind, parsed[0]!.payload), ProtocolError);

  // Reflection: opening with the sender's own receive key fails authentication.
  const second = client.sealJson({ t: "next" });
  const frames = new FrameReader().push(second);
  assert.throws(() => client.open(frames[0]!.kind, frames[0]!.payload), /authentication|sequence/);
});

test("frame reader: partial frames, bad length, unknown kind", () => {
  const body = encodeUnsealedJson({ t: "ping" });
  const reader = new FrameReader();
  assert.deepEqual(reader.push(body.subarray(0, 3)), []);
  assert.deepEqual(reader.push(body.subarray(3, 6)), []);
  const rest = reader.push(body.subarray(6));
  assert.equal(rest.length, 1);
  assert.equal(decodeUnsealedJson(rest[0]!.kind, rest[0]!.payload).t, "ping");

  const tooBig = Buffer.alloc(5);
  tooBig.writeUInt32BE(100 * 1024 * 1024, 0);
  assert.throws(() => new FrameReader(1024).push(tooBig), /ceiling/);

  const badKind = encodeFrame(0, Buffer.from("{}"));
  badKind.writeUInt8(9, 4);
  assert.throws(() => new FrameReader().push(badKind), /kind/);
});

test("sparse: top-k round-trip and error feedback", async () => {
  const corpus = Corpus.fromText("the alphaai weaves idle machines into one training run.");
  const config = { vocab: corpus.vocabSize, contextLength: 4, hidden: 8, embed: 4 };
  const params = initReference(config, "sparse");
  const delta = cloneParams(params).map((tensor) => {
    for (let i = 0; i < tensor.data.length; i += 1) {
      tensor.data[i] = Math.sin(i * 0.37) * 0.5;
    }
    return tensor;
  });

  const compressed = sparsify(delta, 0.2);
  const bytes = encodeSparse(compressed.delta);
  const decoded = decodeSparse(bytes, { tensors: referenceSpec(config).tensors }, referenceSpec(config).numel);
  const dense = denseOf(decoded, referenceSpec(config));

  // Decoding is exact for the coordinates that were kept.
  for (let t = 0; t < dense.length; t += 1) {
    const a = (dense[t] as { data: Float32Array }).data;
    const b = (compressed.decoded[t] as { data: Float32Array }).data;
    assert.deepEqual(Array.from(a), Array.from(b));
  }

  // Error feedback: the residual is exactly what top-k dropped, so the decoded
  // delta plus the residual reconstructs the original delta, and feeding the
  // residual back into the next round adds those coordinates back.
  const residual = updateResidual(delta, compressed.decoded);
  let residualNonZero = 0;
  for (let t = 0; t < residual.length; t += 1) {
    const original = (delta[t] as { data: Float32Array }).data;
    const decodedTensor = (compressed.decoded[t] as { data: Float32Array }).data;
    const drop = (residual[t] as { data: Float32Array }).data;
    for (let i = 0; i < original.length; i += 1) {
      const sum = (decodedTensor[i] as number) + (drop[i] as number);
      assert.ok(Math.abs((original[i] as number) - sum) < 1e-5, `feedback is exact at ${t}:${i}`);
      if (Math.abs(drop[i] as number) > 1e-9) residualNonZero += 1;
    }
  }
  assert.ok(residualNonZero > 0, "top-k left a residual");

  const next = applyErrorFeedback(delta, residual);
  for (let t = 0; t < next.length; t += 1) {
    const original = (delta[t] as { data: Float32Array }).data;
    const drop = (residual[t] as { data: Float32Array }).data;
    const carried = (next[t] as { data: Float32Array }).data;
    for (let i = 0; i < original.length; i += 1) {
      assert.ok(
        Math.abs((carried[i] as number) - ((original[i] as number) + (drop[i] as number))) < 1e-5,
      );
    }
  }
});

test("sparse: decoder rejects unsorted and out-of-range indices", () => {
  const spec = { tensors: [{ name: "x", shape: [4] }] };
  const sorted = Buffer.alloc(4 + 8 + 2 + 4);
  sorted.writeUInt32BE(2, 0);
  sorted.writeUInt32BE(1, 4);
  sorted.writeUInt32BE(2, 8);
  sorted.writeInt8(1, 12);
  sorted.writeInt8(2, 13);
  sorted.writeFloatBE(0.5, 14);
  assert.doesNotThrow(() => decodeSparse(sorted, spec, 4));

  sorted.writeUInt32BE(2, 4);
  sorted.writeUInt32BE(1, 8);
  assert.throws(() => decodeSparse(sorted, spec, 4), /increasing/);

  const outOfRange = Buffer.alloc(4 + 4 + 1 + 4);
  outOfRange.writeUInt32BE(1, 0);
  outOfRange.writeUInt32BE(9, 4);
  outOfRange.writeInt8(1, 8);
  outOfRange.writeFloatBE(0.5, 9);
  assert.throws(() => decodeSparse(outOfRange, spec, 4), /out of range/);
});

test("params: canonical hash, float snapshot and spec hash", async () => {
  const corpus = Corpus.fromText("hash the same weights the same way.");
  const config = { vocab: corpus.vocabSize, contextLength: 4, hidden: 8, embed: 4 };
  const params = initReference(config, "hash");
  const copy = cloneParams(params);
  assert.equal(paramsHash(params), paramsHash(copy));

  const spec = referenceSpec(config);
  assert.equal(specHash(spec), specHash(referenceSpec(config)));

  const snapshot = serializeFloat(params, 3);
  const restored = deserializeFloat(snapshot, spec);
  assert.equal(paramsHash(restored), paramsHash(params));
  for (let t = 0; t < params.length; t += 1) {
    assert.deepEqual(
      Array.from((params[t] as { data: Float32Array }).data),
      Array.from((restored[t] as { data: Float32Array }).data),
    );
  }

  (copy[0] as { data: Float32Array }).data[0] = ((copy[0] as { data: Float32Array }).data[0] as number) + 10;
  assert.notEqual(paramsHash(copy), paramsHash(params));
});

test("snapshot: a chunked plan reassembles the exact fp32 bytes", () => {
  const params = [
    { name: "emb", shape: [300_000] as [number], data: new Float32Array(300_000) },
  ];
  for (let i = 0; i < 300_000; i += 1) (params[0] as { data: Float32Array }).data[i] = Math.sin(i);
  const snapshot = serializeFloat(params, 7);
  const hash = paramsHash(params);

  const plan = planSnapshot(snapshot, hash, MIN_SNAPSHOT_CHUNK);
  assert.ok(plan.start, "a chunked snapshot has a start message");
  assert.equal(plan.chunks.length, 2, "1.2 MB is two 1 MiB parts");
  const [first, second] = plan.chunks;
  assert.ok(first && second);

  const assembler = new SnapshotAssembler();
  assembler.start(plan.start as Record<string, unknown> & { t: string });
  assert.equal(assembler.chunk(first.header, first.blob), null, "a partial snapshot must not be adopted");
  const done = assembler.chunk(second.header, second.blob);
  assert.ok(done, "the last part completes the snapshot");
  assert.deepEqual(done.payload, snapshot.payload);
  assert.equal(
    paramsHash(
      deserializeFloat({
        format: "fp32",
        version: snapshot.version,
        numel: snapshot.numel,
        tensors: snapshot.tensors,
        payload: done.payload,
      }),
    ),
    hash,
  );
});

test("snapshot: malformed chunked snapshots are rejected, never partially adopted", () => {
  const params = [
    { name: "w", shape: [300_000] as [number], data: new Float32Array(300_000).fill(0.5) },
  ];
  const snapshot = serializeFloat(params, 1);
  const plan = planSnapshot(snapshot, paramsHash(params), MIN_SNAPSHOT_CHUNK);
  const start = plan.start as Record<string, unknown> & { t: string };
  const [first, second] = plan.chunks;
  assert.ok(first && second);

  const started = (): SnapshotAssembler => {
    const assembler = new SnapshotAssembler();
    assembler.start(start);
    return assembler;
  };
  assert.throws(() => started().chunk({ ...first.header, offset: 1 }, first.blob), /out of place/);
  assert.throws(() => started().chunk({ ...first.header, index: 1 }, first.blob), /out of place/);
  assert.throws(
    () => started().chunk({ ...first.header, bytes: first.blob.length + 1 }, first.blob),
    /out of place/,
  );
  assert.throws(() => { new SnapshotAssembler().start({ ...start, bytes: Number(start["bytes"]) + 4 }); }, /does not match/);
  assert.throws(() => { new SnapshotAssembler().start({ ...start, numel: Number(start["numel"]) + 1 }); }, /does not match/);
  assert.throws(() => { new SnapshotAssembler().start({ ...start, chunkBytes: 1 }); }, /does not match/);
  assert.throws(() => { new SnapshotAssembler().start({ ...start, format: "int8" }); }, /not fp32/);
  assert.throws(() => { new SnapshotAssembler().start({ ...start, paramsHash: "" }); }, /no parameter hash/);

  // A partial snapshot is dropped by reset and a new start, never mixed in.
  const assembler = started();
  assert.equal(assembler.chunk(first.header, first.blob), null);
  assert.equal(assembler.active, true);
  assembler.reset();
  assert.equal(assembler.active, false);
  assert.throws(() => assembler.chunk(second.header, second.blob), /outside/);
});

test("reference model: local training reduces held-out loss", () => {
  const corpus = Corpus.fromText(SAMPLE_CORPUS);
  const config = { vocab: corpus.vocabSize, contextLength: 8, hidden: 32, embed: 8 };
  const model = createReferenceModel(config);
  const params = initReference(config, "train");
  const sampler = new BatchSampler(corpus.tokenIds({ index: 0, count: 1, start: 0, end: corpus.length }), {
    contextLength: 8,
    batchSize: 8,
  });

  const evalBatches = sampler.batches("eval", 0, 0, 3);
  const before = evaluate(model, params, evalBatches).loss;

  const trainer = new InnerTrainer({
    model,
    config: { ...DEFAULT_RUN, innerSteps: 120, lrInner: 0.3, batchSize: 8, innerDecay: 1, gradClip: 1 },
  });
  const result = trainer.train(params, sampler, "seed", 1, 0);
  const after = evaluate(model, result.local, evalBatches).loss;

  assert.ok(Number.isFinite(before) && Number.isFinite(after));
  assert.ok(after < before, `loss should fall: ${before} -> ${after}`);
  assert.equal(result.delta.length, params.length);
});

test("checkpoints: save, verify, load, and refuse a tampered shard", async () => {
  const dir = await tempDir("ckpt");
  const corpus = Corpus.fromText(SAMPLE_CORPUS);
  const config = { vocab: corpus.vocabSize, contextLength: 8, hidden: 32, embed: 8 };
  const spec = referenceSpec(config);
  const identity = await loadIdentity(path.join(dir, "identity.json"));
  const params = initReference(config, "ckpt");
  const store = new CheckpointStore(path.join(dir, "checkpoints"));

  const saved = await store.save({
    runId: "run-1",
    version: 2,
    params,
    spec,
    specHash: specHash(spec),
    identity,
    shardBytes: 2048,
  });
  assert.ok(saved.manifest.shards.length > 1);
  assert.equal(saved.manifest.paramsHash, paramsHash(params));

  const loaded = await store.load("run-1", 2, spec);
  assert.equal(paramsHash(loaded.params), paramsHash(params));

  // A checkpoint written before the rename still loads: the manifest format is
  // accepted read-only, and its signature is still verified.
  const manifestFile = path.join(store.versionDir("run-1", 2), "manifest.json");
  const current = JSON.parse(await fsp.readFile(manifestFile, "utf8")) as CheckpointManifest;
  const body = { ...current } as Record<string, unknown>;
  delete body["signature"];
  delete body["ed"];
  const legacyBody = { ...body, format: LEGACY_CHECKPOINT_FORMAT } as unknown as CheckpointManifestBody;
  await fsp.writeFile(manifestFile, JSON.stringify(signManifest(legacyBody, identity), null, 2));
  const legacy = await store.load("run-1", 2, spec);
  assert.equal(paramsHash(legacy.params), paramsHash(params), "the pre-rename checkpoint changed the weights");
  assert.equal(legacy.manifest.format, LEGACY_CHECKPOINT_FORMAT);

  // Corrupt one shard: loading must fail, not silently load a different model.
  const shard = saved.manifest.shards[0]!;
  const file = path.join(store.versionDir("run-1", 2), `${shard.hash}.shard`);
  const bytes = await fsp.readFile(file);
  bytes[0] = (bytes[0] as number) ^ 0xff;
  await fsp.writeFile(file, bytes);
  await assert.rejects(() => store.load("run-1", 2, spec), /does not match its hash/);
});

test("aggregation: rejects a reversed update and a norm outlier", async () => {
  const corpus = Corpus.fromText(SAMPLE_CORPUS);
  const config = { vocab: corpus.vocabSize, contextLength: 4, hidden: 8, embed: 4 };
  const spec = referenceSpec(config);
  const base = initReference(config, "agg").map((tensor) => ({
    ...tensor,
    data: new Float32Array(tensor.data.map((_, i) => Math.sin(i * 0.21))),
  }));

  const reversed = cloneParams(base).map((tensor) => {
    for (let i = 0; i < tensor.data.length; i += 1) tensor.data[i] = -(tensor.data[i] as number);
    return tensor;
  });
  const huge = cloneParams(base).map((tensor) => {
    for (let i = 0; i < tensor.data.length; i += 1) tensor.data[i] = (tensor.data[i] as number) * 100;
    return tensor;
  });

  const result = aggregate(
    [
      { peerIndex: 0, delta: base, samples: 8, reputation: 1 },
      { peerIndex: 1, delta: cloneParams(base), samples: 8, reputation: 1 },
      { peerIndex: 2, delta: reversed, samples: 8, reputation: 1 },
      { peerIndex: 3, delta: huge, samples: 8, reputation: 1 },
    ],
    { spec, config: DEFAULT_RUN.verification },
  );

  assert.deepEqual(result.accepted.sort(), [0, 1]);
  assert.ok(result.rejected.some((entry) => entry.peerIndex === 2), "reversed update is rejected");
  assert.ok(result.rejected.some((entry) => entry.peerIndex === 3), "norm outlier is rejected");
});

test("reputation: three strikes ban a peer", () => {
  const book = new ReputationBook();
  assert.equal(book.isBanned(5), false);
  assert.equal(book.strike(5, "malformed"), false);
  assert.equal(book.strike(5, "cosine"), false);
  assert.equal(book.strike(5, "norm"), true);
  assert.equal(book.isBanned(5), true);
  assert.equal(book.score(5), 0);
  book.recordAccepted(6, 0.9);
  assert.ok(book.score(6) > 0.5);
});

test("trust store: first use records, a changed key is a mismatch, bans persist", async () => {
  const dir = await tempDir("trust");
  const file = path.join(dir, "trust.json");
  const store = await TrustStore.load(file);
  const key = Buffer.alloc(32, 3);
  assert.equal(store.check("n".repeat(64), key), "new");
  store.remember("n".repeat(64), key, undefined, "run-1");
  assert.equal(store.check("n".repeat(64), key), "known");
  assert.equal(store.check("n".repeat(64), Buffer.alloc(32, 4)), "mismatch");
  store.ban("n".repeat(64));
  await store.save();

  const loaded = await TrustStore.load(file);
  assert.equal(loaded.isBanned("n".repeat(64)), true);
});

test("ui: the stop API answers before the daemon stops", async () => {
  let stopped = false;
  let signal: (() => void) | null = null;
  const stopping = new Promise<void>((resolve) => {
    signal = resolve;
  });
  const server = await startUiServer({
    source: {
      snapshot: () => ({}),
      stop: async () => {
        // A slow stop used to delay the response past the client's patience.
        await new Promise((resolve) => setTimeout(resolve, 200));
        stopped = true;
        signal?.();
      },
    },
    log: new Logger("ui-test", "warn"),
    host: "127.0.0.1",
    port: 0,
    token: "test-token",
  });
  try {
    const base = server.url.split("?")[0].replace(/\/+$/, "");
    const response = await fetch(`${base}/api/stop`, {
      method: "POST",
      headers: { authorization: "Bearer test-token" },
    });
    assert.equal(response.status, 200);
    // The stop takes 200 ms, so had the API awaited it the source would have
    // finished by now. This is a flag check, not a wall-clock budget.
    assert.equal(stopped, false, "the API answered after the daemon had stopped");
    await stopping;
    assert.equal(stopped, true);
  } finally {
    await server.close();
  }
});

test("home: the pre-rename WEFT_DIR is honoured with a warning", async () => {
  const current = process.env["ALPHAAI_DIR"];
  const legacy = process.env["WEFT_DIR"];
  const warnings: string[] = [];
  const onWarning = (warning: Error): void => {
    warnings.push(warning.message);
  };
  process.on("warning", onWarning);
  try {
    delete process.env["ALPHAAI_DIR"];
    const dir = path.join(os.tmpdir(), "alphaai-legacy-home");
    process.env["WEFT_DIR"] = dir;
    assert.equal(alphaaiHome(), dir, "the pre-rename home was not honoured");
    await new Promise((resolve) => setImmediate(resolve));
    assert.ok(
      warnings.some((message) => message.includes("WEFT_DIR")),
      "the pre-rename name was not announced",
    );
  } finally {
    process.off("warning", onWarning);
    if (current === undefined) delete process.env["ALPHAAI_DIR"];
    else process.env["ALPHAAI_DIR"] = current;
    if (legacy === undefined) delete process.env["WEFT_DIR"];
    else process.env["WEFT_DIR"] = legacy;
  }
});

test("home: an existing ~/.weft is read when ~/.alphaai does not exist", async () => {
  const previous = {
    home: process.env["HOME"],
    profile: process.env["USERPROFILE"],
    current: process.env["ALPHAAI_DIR"],
    legacy: process.env["WEFT_DIR"],
  };
  const fake = await fsp.mkdtemp(path.join(os.tmpdir(), "alphaai-home-"));
  await fsp.mkdir(path.join(fake, ".weft"));
  delete process.env["ALPHAAI_DIR"];
  delete process.env["WEFT_DIR"];
  process.env["HOME"] = fake;
  process.env["USERPROFILE"] = fake;
  try {
    assert.equal(alphaaiHome(), path.join(fake, ".weft"), "the pre-rename home was not read");
  } finally {
    const restore = [
      ["HOME", previous.home],
      ["USERPROFILE", previous.profile],
      ["ALPHAAI_DIR", previous.current],
      ["WEFT_DIR", previous.legacy],
    ] as const;
    for (const [key, value] of restore) {
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
    await fsp.rm(fake, { recursive: true, force: true });
  }
});

test("config: pre-rename environment variables still apply", () => {
  const config = applyEnv(DEFAULT_CONFIG, {
    WEFT_PORT: "7756",
    WEFT_UI_PORT: "7757",
    WEFT_SEEDS: "one, two",
    WEFT_NAME: "legacy-name",
    WEFT_WORKER: "python -m alphaai_pytorch.cli",
    WEFT_LOG: "debug",
  });
  assert.equal(config.node.listenPort, 7756);
  assert.equal(config.node.uiPort, 7757);
  assert.deepEqual(config.node.seeds, ["one", "two"]);
  assert.equal(config.node.name, "legacy-name");
  assert.equal(config.node.workerCommand, "python -m alphaai_pytorch.cli");
  assert.equal(config.node.logLevel, "debug");
});
