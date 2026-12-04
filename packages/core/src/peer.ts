/**
 * The peer: joins one run, trains locally and applies the coordinator's step.
 *
 * A peer keeps two things local by construction:
 *   - its data shard (it is the only machine that reads those bytes), and
 *   - its inner optimizer state (Adam moments), which is never sent.
 *
 * Every round it sends one sparse int8 pseudogradient. At the end of the round
 * it reconstructs the coordinator's next parameters *exactly*, by adding the
 * same decoded step to the same starting point, and verifies the canonical
 * hash. On a mismatch it resyncs instead of silently diverging.
 */
import fsp from "node:fs/promises";
import path from "node:path";
import { WorkerBridge } from "./bridge.ts";
import { applyErrorFeedback, decodeSparse, encodeSparse, sparsify, updateResidual } from "./compression.ts";
import type { NodeConfig, RunConfig } from "./config.ts";
import type { Identity, PinSet, TrustStore } from "./crypto.ts";
import { BatchSampler, type Corpus, type ShardRange } from "./dataset.ts";
import { connect, type Connection } from "./net.ts";
import {
  assertParamsMatchSpec,
  cloneParams,
  deserializeFloat,
  type FloatSnapshot,
  type ModelSpec,
  type Params,
  paramsHash,
  serializeFloat,
  type Shape,
  type TensorSpec,
  paramsFitInFile,
  specHash,
} from "./params.ts";
import type { JsonMessage } from "./protocol.ts";
import { SnapshotAssembler } from "./snapshot.ts";
import {
  createReferenceModel,
  referenceConfigOf,
  type TrainableModel,
} from "./reference-model.ts";
import { decideSchedule, detectCaps, type HostCaps } from "./scheduler.ts";
import { PeerStore, peersDir } from "./store.ts";
import type { Telemetry } from "./telemetry.ts";
import { evaluate, InnerTrainer, type TrainerState } from "./trainer.ts";
import type { SpotCheckReport } from "./verification.ts";
import { b64, formatBytes, nowMs, sha256hex, sleep, type Logger } from "./util.ts";

export interface PeerOptions {
  identity: Identity;
  trust: TrustStore;
  nodeConfig: NodeConfig;
  model: TrainableModel;
  corpus: Corpus;
  log: Logger;
  telemetry: Telemetry;
  pins?: PinSet;
  worker?: WorkerBridge | null;
}

export interface JoinTarget {
  host: string;
  port: number;
  runId: string;
  invite: string;
}

interface RoundContext {
  round: number;
  seed: string;
  startParams: Params;
  trainerState: TrainerState;
  residualBefore: Params | null;
  updateChecksum: string;
  byteLength: number;
}

export class PeerClient {
  readonly identity: Identity;
  readonly trust: TrustStore;
  readonly nodeConfig: NodeConfig;
  model: TrainableModel;
  readonly corpus: Corpus;
  readonly log: Logger;
  readonly telemetry: Telemetry;
  readonly worker: WorkerBridge | null;
  readonly #pins: PinSet;

  runId = "";
  index = -1;
  runConfig: RunConfig | null = null;
  spec: ModelSpec;
  params: Params | null = null;
  version = 0;
  round = 0;
  paramsHash = "";
  shard: ShardRange = { index: 0, count: 1, start: 0, end: 0 };
  connected = false;

  #connection: Connection | null = null;
  #target: JoinTarget | null = null;
  #trainer: InnerTrainer | null = null;
  #sampler: BatchSampler | null = null;
  #residual: Params | null = null;
  #lastRound: RoundContext | null = null;
  #snapshots = new SnapshotAssembler();
  #caps: HostCaps | null = null;
  #stopping = false;
  #backoff = 1000;
  #heartbeat: NodeJS.Timeout | null = null;
  #resolveReady: ((value: void) => void) | null = null;
  #rejectReady: ((error: Error) => void) | null = null;
  #shardHolders = new Map<string, { version: number }>();
  #checkpoints = path.join(peersDir(), "checkpoints");
  #reconnects = 0;
  #refused = false;
  #queue: Promise<void> = Promise.resolve();

  constructor(options: PeerOptions) {
    this.identity = options.identity;
    this.trust = options.trust;
    this.nodeConfig = options.nodeConfig;
    this.model = options.model;
    this.corpus = options.corpus;
    this.log = options.log;
    this.telemetry = options.telemetry;
    this.worker = options.worker ?? null;
    this.#pins = options.pins ?? {};
    this.spec = options.model.spec;
  }

  /** Connect, join the run and stay connected. Resolves when admitted. */
  async join(target: JoinTarget): Promise<void> {
    this.#target = target;
    this.runId = target.runId;
    this.#caps = await detectCaps().catch(() => null);
    await this.#connectAndJoin();
    this.#heartbeat = setInterval(() => this.#sendHeartbeat(), this.nodeConfig.heartbeatIntervalMs);
    this.#heartbeat.unref?.();
  }

  async stop(reason = "peer stopped"): Promise<void> {
    this.#stopping = true;
    this.#rejectReady?.(new Error(reason));
    this.#rejectReady = null;
    this.#resolveReady = null;
    if (this.#heartbeat) clearInterval(this.#heartbeat);
    this.#heartbeat = null;
    this.#connection?.send({ t: "bye", reason });
    this.#connection?.close(reason);
    this.worker?.close();
  }

  snapshot(): Record<string, unknown> {
    return {
      role: "peer",
      runId: this.runId,
      peerIndex: this.index,
      round: this.round,
      version: this.version,
      paramsHash: this.paramsHash,
      connected: this.connected,
      shard: this.shard,
      worker: this.worker ? { alive: this.worker.alive, pid: this.worker.pid } : null,
      spec: this.spec,
      config: this.runConfig,
      reconnects: this.#reconnects,
      bytesIn: this.#connection?.bytesIn ?? 0,
      bytesOut: this.#connection?.bytesOut ?? 0,
    };
  }

  /* ── connection and admission ─────────────────────────────────── */

  async #connectAndJoin(): Promise<void> {
    const target = this.#target;
    if (!target) throw new Error("join target is missing");

    const connection = await connect({
      host: target.host,
      port: target.port,
      identity: this.identity,
      trust: this.trust,
      pins: this.#pins,
      purpose: "join",
      bandwidthKbps: this.nodeConfig.bandwidthKbps,
      timeoutMs: this.nodeConfig.handshakeTimeoutMs,
    });

    this.#connection = connection;
    this.connected = true;
    this.telemetry.emit("status", { state: "connected", runId: target.runId });

    const joined = new Promise<void>((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error("join timed out")), 30_000);
      timer.unref?.();
      this.#resolveReady = () => {
        clearTimeout(timer);
        resolve();
      };
      this.#rejectReady = (error) => {
        clearTimeout(timer);
        reject(error);
      };
    });

    connection.on({
      onMessage: (message) => this.#enqueue(() => this.#onMessage(message)),
      onBlob: (header, blob) => this.#enqueue(() => this.#onBlob(header, blob)),
      onClose: (reason) => {
        this.connected = false;
        this.telemetry.status = "disconnected";
        this.telemetry.emit("status", { state: "disconnected", reason });
        this.#rejectReady?.(new Error(reason));
        this.#rejectReady = null;
        // A permanent refusal (bad invite, wrong run, banned peer) is not a
        // transient network fault: retrying it forever would just hammer the
        // coordinator with a token that cannot work.
        if (!this.#stopping && !this.#refused) void this.#reconnect();
      },
    });
    void connection.pump();

    connection.send({
      t: "join",
      runId: target.runId,
      invite: target.invite,
      peerName: this.nodeConfig.name || `alphaai-${this.identity.fingerprint()}`,
      // The run pins its spec in the coordinator's snapshot, so a joining peer
      // adopts it at join_ok. Neither a reference peer nor a worker holds the
      // run's spec yet, so an empty hash means "check nothing here".
      specHash: "",
      datasetHashes: [this.corpus.sha256],
      caps: {
        cpu: this.#caps?.cpuCount ?? 1,
        gpu: this.#caps?.gpu ?? undefined,
        ramMB: this.#caps?.freeMemMB ?? 0,
      },
      nonce: b64(globalThis.crypto.getRandomValues(new Uint8Array(16))),
    });

    try {
      await joined;
    } catch (error) {
      // A failed join must not leave an authenticated socket open.
      connection.close("join failed");
      this.#connection = null;
      this.connected = false;
      throw error;
    }
    this.log.info("joined the run", { runId: this.runId, peer: this.index, shard: this.shard });
  }

  async #reconnect(): Promise<void> {
    if (this.#stopping) return;
    this.#reconnects += 1;
    const delay = this.#backoff;
    this.#backoff = Math.min(this.#backoff * 2, 60_000);
    this.log.warn("reconnecting", { inMs: delay, attempt: this.#reconnects });
    await sleep(delay);
    if (this.#stopping) return;
    try {
      await this.#connectAndJoin();
      this.#backoff = 1000;
    } catch (error) {
      this.log.error("reconnect failed", { error: (error as Error).message });
      await this.#reconnect();
    }
  }

  /** Serialise message handling: a result never overtakes its round start. */
  #enqueue(action: () => Promise<void> | void): void {
    this.#queue = this.#queue.then(action).catch((error: unknown) => {
      this.log.error("message handler failed", { error: (error as Error).message });
    });
  }

  #sendHeartbeat(): void {
    if (!this.connected || !this.#connection) return;
    this.#connection.send({
      t: "heartbeat",
      round: this.round,
      progress: 0,
      loader: this.worker?.alive ? "worker" : "reference",
    });
  }

  /* ── messages ─────────────────────────────────────────────────── */

  async #onMessage(message: JsonMessage): Promise<void> {
    switch (message.t) {
      case "join_ok":
        await this.#onJoinOk(message);
        return;
      case "join_err": {
        const code = String(message["code"]);
        this.#refused = true;
        this.log.error("join refused", { code, message: String(message["message"]) });
        this.#rejectReady?.(new Error(`${code}: ${String(message["message"])}`));
        this.#rejectReady = null;
        this.#connection?.close(`join refused: ${code}`);
        return;
      }
      case "round_start":
        await this.#onRoundStart(message);
        return;
      case "round_result":
        await this.#onRoundResult(message, null);
        return;
      case "shard_update":
        this.#onShardUpdate(message);
        return;
      case "spotcheck_request":
        await this.#onSpotCheck(message);
        return;
      case "eval_request":
        await this.#onEvalRequest(message);
        return;
      case "checkpoint_announce":
        await this.#onCheckpointAnnounce(message);
        return;
      case "shard_get":
        await this.#onShardGet(message);
        return;
      case "heartbeat_ok":
        this.telemetry.emit("status", { state: "alive", round: this.round });
        return;
      case "params_snapshot_start":
        this.#onSnapshotStart(message);
        return;
      case "params_snapshot_chunk":
        this.#snapshotError("chunk outside a chunked snapshot");
        return;
      case "bye":
        this.#stopping = true;
        this.#connection?.close("coordinator said goodbye");
        return;
      case "error":
        this.log.warn("coordinator reported an error", {
          code: String(message["code"] ?? ""),
          message: String(message["message"] ?? ""),
          fatal: Boolean(message["fatal"]),
        });
        return;
      default:
        this.log.debug("ignored an unknown message", { t: message.t });
    }
  }

  async #onJoinOk(message: JsonMessage): Promise<void> {
    this.#snapshots.reset();
    this.runId = String(message["runId"] ?? this.runId);
    this.index = Number(message["peerIndex"] ?? -1);
    this.round = Number(message["round"] ?? 0);
    this.runConfig = (message["config"] as RunConfig) ?? this.runConfig;
    const pinned = message["spec"] as ModelSpec | undefined;
    if (pinned) this.#adoptSpec(pinned);
    this.version = Number(message["paramsVersion"] ?? 0);

    const shard = message["shard"] as { start: number; end: number } | undefined;
    if (shard) {
      this.shard = { index: this.index, count: 1, start: shard.start, end: shard.end };
    }

    this.telemetry.config = this.runConfig;
    this.telemetry.spec = this.spec;
    this.telemetry.round = this.round;
    this.telemetry.version = this.version;
    this.telemetry.status = "joined";
    this.telemetry.emit("peer", { event: "joined", peerIndex: this.index, shard: this.shard });

    this.log.info("join accepted", {
      runId: this.runId,
      peer: this.index,
      round: this.round,
      version: this.version,
      shard: this.shard,
    });
  }

  /**
   * The run pins one model spec. A reference peer starts from a placeholder and
   * only learns the pinned spec at join_ok, so it rebuilds the reference model
   * there; otherwise a run with any other seqLen could never be joined at all.
   * A worker peer builds the run's model itself, so its spec must already match.
   */
  #adoptSpec(pinned: ModelSpec): void {
    if (this.worker) {
      // A worker peer holds a placeholder model here; the worker itself built
      // the run's model. Pin the run's spec so snapshots and updates decode
      // against it, and leave training to the worker.
      this.spec = pinned;
      return;
    }
    if (specHash(pinned) === specHash(this.spec)) return;
    const rebuilt = createReferenceModel(referenceConfigOf(pinned));
    if (specHash(rebuilt.spec) !== specHash(pinned)) {
      this.log.warn("could not rebuild the run's reference model; keeping this one", {
        pinned: specHash(pinned).slice(0, 12),
      });
      return;
    }
    this.model = rebuilt;
    this.spec = rebuilt.spec;
    this.log.info("adopted the run's model spec", {
      arch: this.spec.arch,
      numel: this.spec.numel,
      hash: specHash(this.spec).slice(0, 12),
    });
  }

  #onShardUpdate(message: JsonMessage): void {
    const shard = message["shard"] as { start: number; end: number } | undefined;
    if (!shard) return;
    this.shard = { index: this.index, count: this.shard.count, start: shard.start, end: shard.end };
    this.#rebuildSampler();
    this.log.info("data shard reassigned", { start: shard.start, end: shard.end });
    this.telemetry.emit("status", { state: "shard", shard: this.shard });
  }

  async #onBlob(header: JsonMessage, blob: Buffer): Promise<void> {
    switch (header["t"]) {
      case "params_snapshot":
        this.#snapshots.reset();
        await this.#adoptSnapshot(header, blob);
        return;
      case "params_snapshot_chunk":
        await this.#onSnapshotChunk(header, blob);
        return;
      case "round_result":
        await this.#onRoundResult(header, blob);
        return;
      case "shard_data":
        await this.#onShardData(header, blob);
        return;
      default:
        this.log.debug("ignored an unknown blob", { t: header.t });
    }
  }

  /** Begin a snapshot too large for one frame; the assembler validates it. */
  #onSnapshotStart(message: JsonMessage): void {
    try {
      this.#snapshots.start(message);
    } catch (error) {
      this.#snapshotError((error as Error).message);
    }
  }

  /** Fill one validated part; adopt only when the snapshot is complete. */
  async #onSnapshotChunk(message: JsonMessage, blob: Buffer): Promise<void> {
    try {
      const done = this.#snapshots.chunk(message, blob);
      if (done) await this.#adoptSnapshot(done.header, done.payload);
    } catch (error) {
      this.#snapshotError((error as Error).message);
    }
  }

  #snapshotError(detail: string): void {
    this.#snapshots.reset();
    this.log.warn("rejected a chunked snapshot", { detail });
    this.#connection?.send({ t: "resync", reason: detail });
  }

  async #adoptSnapshot(header: JsonMessage, blob: Buffer): Promise<void> {
    if (!this.runConfig) throw new Error("join_ok must arrive before parameters");
    if (header["format"] !== "fp32") {
      this.#snapshotError("snapshot is not fp32");
      return;
    }
    const snapshot: FloatSnapshot = {
      format: "fp32",
      version: Number(header["version"] ?? 0),
      numel: Number(header["numel"] ?? 0),
      tensors: header["tensors"] as FloatSnapshot["tensors"],
      payload: blob,
    };
    const params = deserializeFloat(snapshot, this.spec);
    const actual = paramsHash(params);
    const expected = String(header["paramsHash"] ?? "");
    if (expected === "" || expected !== actual) {
      this.log.warn("the snapshot does not match its own hash; asking again", {
        expected: expected.slice(0, 12),
        actual: actual.slice(0, 12),
      });
      this.#connection?.send({ t: "resync", reason: "bad snapshot hash" });
      return;
    }

    this.params = params;
    this.version = snapshot.version;
    this.paramsHash = actual;
    this.#residual = null;
    this.#lastRound = null;
    this.#rebuildSampler();
    this.#trainer = new InnerTrainer({ model: this.model, config: this.runConfig });

    await this.#saveLocal();
    this.telemetry.version = this.version;
    this.telemetry.paramsHash = actual;
    this.telemetry.status = "ready";
    this.telemetry.emit("status", { state: "ready", version: this.version });
    this.#resolveReady?.();
    this.#resolveReady = null;

    this.log.info("adopted parameters", { version: this.version, hash: actual.slice(0, 12) });
  }

  #rebuildSampler(): void {
    if (!this.runConfig) return;
    const text = this.corpus.shardText(this.shard);
    const vocab = this.corpus.vocab;
    const tokens: number[] = [];
    for (const char of text) {
      const id = vocab.get(char);
      if (id !== undefined) tokens.push(id);
    }
    const contextLength = Math.max(2, Math.min(this.runConfig.seqLen, 64));
    this.#sampler = new BatchSampler(tokens, { contextLength, batchSize: this.runConfig.batchSize });
    if (tokens.length <= contextLength + 1) {
      this.log.warn("this shard is too small to train on", { tokens: tokens.length, shard: this.shard });
    }
  }

  /* ── rounds ───────────────────────────────────────────────────── */

  async #onRoundStart(message: JsonMessage): Promise<void> {
    const config = this.runConfig;
    const trainer = this.#trainer;
    const sampler = this.#sampler;
    if (!config || !trainer || !sampler || !this.params) return;

    const round = Number(message["round"] ?? 0);
    const seed = String(message["seed"] ?? "");
    const baseVersion = Number(message["baseVersion"] ?? -1);
    if (baseVersion !== this.version) {
      this.log.warn("round started from an unexpected version; asking for parameters", {
        baseVersion,
        version: this.version,
      });
      this.#connection?.send({ t: "resync", reason: "version mismatch" });
      return;
    }

    this.round = round;
    const schedule = this.#caps
      ? decideSchedule(this.#caps, this.nodeConfig)
      : { allowed: true, threads: 1, bandwidthKbps: 0 };
    if (!schedule.allowed) {
      this.log.info("paused for this round", { reason: schedule.reason, round });
      this.telemetry.status = "paused";
      this.telemetry.emit("status", { state: "paused", reason: schedule.reason });
      return;
    }

    const startParams = cloneParams(this.params);
    const trainerState = trainer.snapshotState();
    const residualBefore = this.#residual ? cloneParams(this.#residual) : null;
    const began = nowMs();
    this.telemetry.status = "training";
    this.telemetry.emit("status", { state: "training", round });

    let bytes: Buffer;
    let checksum: string;
    let loss = Number.NaN;
    let tokens = 0;
    let samples = 0;
    let steps = config.innerSteps;
    let elapsed = 0;
    let replayable = true;

    if (this.worker && this.worker.alive) {
      try {
        const update = await this.#trainWithWorker(round, seed, startParams);
        bytes = update.blob;
        checksum = sha256hex(bytes);
        loss = Number(update.loss);
        tokens = Number(update.tokens);
        samples = Number(update.samples);
        steps = Number(update.steps);
        elapsed = nowMs() - began;
        replayable = false;
      } catch (error) {
        this.log.error("the worker failed this round; skipping it", {
          error: (error as Error).message,
        });
        return;
      }
    } else {
      const result = trainer.train(startParams, sampler, seed, round, this.index);
      const feedback = applyErrorFeedback(result.delta, residualBefore);
      const compressed = sparsify(feedback, config.topK);
      bytes = encodeSparse(compressed.delta);
      checksum = sha256hex(bytes);
      loss = result.stats.loss;
      tokens = result.stats.tokens;
      samples = result.stats.samples;
      steps = result.stats.steps;
      elapsed = result.stats.timeMs;
      this.#residual = updateResidual(feedback, compressed.decoded);
    }

    if (Number.isFinite(loss)) this.telemetry.loss = loss;

    this.#lastRound = replayable
      ? { round, seed, startParams, trainerState, residualBefore, updateChecksum: checksum, byteLength: bytes.length }
      : null;

    this.#connection?.sendBlob(
      {
        t: "update",
        round,
        baseVersion: this.version,
        peerIndex: this.index,
        numel: this.spec.numel,
        k: 0,
        format: "sparse-int8-topk-v1",
        stats: {
          loss,
          tokens,
          samples,
          steps,
          timeMs: elapsed,
          checksum,
        },
      },
      bytes,
    );

    this.telemetry.emit("round", {
      event: "trained",
      round,
      loss: Number.isFinite(loss) ? loss : null,
      bytes: bytes.length,
      steps,
    });
    this.log.info("round trained", {
      round,
      loss: Number.isFinite(loss) ? loss.toFixed(4) : "n/a",
      update: formatBytes(bytes.length),
      steps,
    });
  }

  async #onRoundResult(header: JsonMessage, blob: Buffer | null): Promise<void> {
    const round = Number(header["round"] ?? 0);
    const version = Number(header["version"] ?? this.version);
    const expectedHash = String(header["paramsHash"] ?? "");
    if (!this.params) return;

    if (version === this.version) {
      this.round = round;
      return;
    }
    if (version !== this.version + 1) {
      this.log.warn("round result skipped a version; resyncing", { version, local: this.version });
      this.#connection?.send({ t: "resync", reason: "version gap" });
      return;
    }

    let step: Params | null = null;
    if (blob && blob.length > 0) {
      try {
        step = decodeSparseAsParams(blob, this.spec);
      } catch (error) {
        this.log.error("the broadcast step is malformed", { error: (error as Error).message });
        this.#connection?.send({ t: "resync", reason: "malformed step" });
        return;
      }
    } else if (expectedHash !== "" && expectedHash !== this.paramsHash) {
      // A round with no broadcast cannot change the parameters: their hashes
      // must agree, or this node missed a step.
      this.log.warn("a round without a step changed the hash; resyncing", { round });
      this.#connection?.send({ t: "resync", reason: "hash moved without a step" });
      return;
    }

    let next: Params;
    if (step) {
      const base = this.#lastRound?.round === round ? this.#lastRound.startParams : this.params;
      next = cloneParams(base);
      for (let t = 0; t < next.length; t += 1) {
        const p = (next[t] as { data: Float32Array }).data;
        const s = (step[t] as { data: Float32Array }).data;
        for (let i = 0; i < p.length && i < s.length; i += 1) p[i] = (p[i] as number) + (s[i] as number);
      }
      const actual = paramsHash(next);
      if (expectedHash !== "" && expectedHash !== actual) {
        this.log.warn("applied step does not reproduce the coordinator hash; resyncing", {
          round,
          expected: expectedHash.slice(0, 12),
          actual: actual.slice(0, 12),
        });
        this.#connection?.send({ t: "resync", reason: "apply mismatch" });
        return;
      }
      this.params = next;
      this.paramsHash = actual;
    }

    this.version = version;
    this.round = round;
    this.#lastRound = null;
    this.telemetry.round = round;
    this.telemetry.version = version;
    this.telemetry.paramsHash = this.paramsHash;
    await this.#saveLocal();

    if (step && this.worker && this.worker.alive) {
      const payload = blob as Buffer;
      try {
        const applied = await this.worker.request(
          {
            t: "apply_delta",
            version,
            format: "sparse-int8-topk-v1",
            payload: payload.toString("base64"),
            expectHash: expectedHash,
          },
          ["applied"],
          60_000,
        );
        const workerHash = String(applied["paramsHash"] ?? "");
        if (workerHash !== "" && workerHash !== this.paramsHash) {
          this.log.warn("the worker drifted; reloading its parameters", {
            workerHash: workerHash.slice(0, 12),
          });
          await this.#pushParamsToWorker();
        }
      } catch (error) {
        this.log.error("could not hand the step to the worker", { error: (error as Error).message });
      }
    }

    this.telemetry.emit("round", {
      event: "applied",
      round,
      version,
      hash: this.paramsHash.slice(0, 12),
    });
    this.log.info("round applied", { round, version });
  }

  async #saveLocal(): Promise<void> {
    if (!this.params) return;
    if (!paramsFitInFile(this.params)) return; // a large model relies on the next snapshot
    try {
      await PeerStore.forRun(this.runId).save(this.params, this.version, this.round, this.paramsHash);
    } catch (error) {
      this.log.warn("could not save the local copy", { error: (error as Error).message });
    }
  }

  /* ── spot-checks, evaluation, checkpoints ─────────────────────── */

  async #onSpotCheck(message: JsonMessage): Promise<void> {
    const challenge = String(message["challenge"] ?? "");
    const round = Number(message["round"] ?? -1);
    const last = this.#lastRound;
    const config = this.runConfig;

    if (!last || last.round !== round || !this.#sampler || !config) {
      this.#connection?.send({
        t: "error",
        code: "round_closed",
        message: "no replayable round state for this spot-check",
        fatal: false,
      });
      return;
    }

    if (this.worker && this.worker.alive) {
      // A PyTorch replay would need the worker's optimizer state, so this peer
      // says so instead of pretending to reproduce it.
      this.#connection?.send({
        t: "error",
        code: "round_closed",
        message: "a worker round cannot be replayed by the daemon",
        fatal: false,
      });
      return;
    }

    try {
      const fresh = new InnerTrainer({ model: this.model, config });
      const replayed = fresh.replay(
        last.startParams,
        this.#sampler,
        last.seed,
        last.round,
        this.index,
        last.trainerState,
      );
      const feedback = applyErrorFeedback(replayed.delta, last.residualBefore);
      const compressed = sparsify(feedback, config.topK);
      const bytes = encodeSparse(compressed.delta);
      const report: SpotCheckReport = {
        checksum: sha256hex(bytes),
        norm: 0,
      };
      this.#connection?.send({ t: "spotcheck_result", challenge, report, norm: report.norm });
      this.log.info("answered a spot-check", {
        round,
        matches: report.checksum === last.updateChecksum,
      });
    } catch (error) {
      this.log.error("spot-check replay failed", { error: (error as Error).message });
      this.#connection?.send({
        t: "error",
        code: "internal",
        message: "spot-check replay failed",
        fatal: false,
      });
    }
  }

  async #onEvalRequest(message: JsonMessage): Promise<void> {
    if (!this.params || !this.runConfig) return;
    const seed = String(message["seed"] ?? "");
    const version = Number(message["version"] ?? this.version);

    // With a PyTorch worker the model in front of us is not the reference
    // model: ask the worker to evaluate its own tensors.
    if (this.worker && this.worker.alive) {
      try {
        const reply = await this.worker.request(
          {
            t: "eval",
            seed,
            version,
            shard: { start: this.shard.start, end: this.shard.end },
            seqLen: this.runConfig.seqLen,
            batchSize: this.runConfig.batchSize,
            maxBatches: 4,
          },
          ["eval_result"],
          120_000,
        );
        this.#connection?.send({
          t: "eval_report",
          version,
          loss: Number(reply["loss"] ?? Number.NaN),
          samples: Number(reply["samples"] ?? 0),
          tokens: Number(reply["tokens"] ?? 0),
        });
      } catch (error) {
        this.log.warn("the worker could not evaluate", { error: (error as Error).message });
      }
      return;
    }

    if (!this.#sampler) return;
    const batches = this.#sampler.batches(`eval|${seed}`, 0, this.index, 4);
    const result = evaluate(this.model, this.params, batches);
    this.#connection?.send({
      t: "eval_report",
      version,
      loss: result.loss,
      samples: result.samples,
      tokens: result.tokens,
    });
  }

  async #onCheckpointAnnounce(message: JsonMessage): Promise<void> {
    const version = Number(message["version"] ?? 0);
    const manifest = message["manifest"] as
      | { shards?: Array<{ hash: string; size: number }> }
      | undefined;
    const shards = manifest?.shards ?? [];
    if (shards.length === 0) return;

    const wanted = Math.min(
      Math.max(0, this.runConfig?.verification.redundantShards ?? 2),
      shards.length,
    );
    const { Rng } = await import("./util.ts");
    const rng = new Rng(`host|${this.runId}|${version}|${this.index}`);
    for (const position of rng.sample(shards.length, wanted)) {
      const shard = shards[position];
      if (!shard) continue;
      this.#connection?.send({ t: "shard_get", hash: shard.hash, version });
    }
    this.log.info("offered to host checkpoint shards", { version, wanted });
  }

  async #onShardData(header: JsonMessage, blob: Buffer): Promise<void> {
    const hash = String(header["hash"] ?? "");
    if (!/^[0-9a-f]{64}$/.test(hash) || sha256hex(blob) !== hash) {
      this.log.warn("refused a corrupted checkpoint shard", { hash: hash.slice(0, 12) });
      return;
    }
    const version = Number(header["version"] ?? 0);
    const dir = path.join(this.#checkpoints, this.runId, `v${String(version).padStart(8, "0")}`);
    try {
      await fsp.mkdir(dir, { recursive: true, mode: 0o700 });
      await fsp.writeFile(path.join(dir, `${hash}.shard`), blob, { mode: 0o600 });
      this.#shardHolders.set(hash, { version });
      this.log.info("hosting a checkpoint shard", { hash: hash.slice(0, 12), bytes: blob.length });
      this.telemetry.emit("checkpoint", { event: "hosted", hash, bytes: blob.length });
    } catch (error) {
      this.log.warn("could not store a checkpoint shard", { error: (error as Error).message });
    }
  }

  async #onShardGet(message: JsonMessage): Promise<void> {
    const hash = String(message["hash"] ?? "");
    if (!/^[0-9a-f]{64}$/.test(hash)) return;
    const held = this.#shardHolders.get(hash);
    if (!held) return;
    const file = path.join(
      this.#checkpoints,
      this.runId,
      `v${String(held.version).padStart(8, "0")}`,
      `${hash}.shard`,
    );
    const bytes = await fsp.readFile(file).catch(() => null);
    if (!bytes) return;
    this.#connection?.sendBlob({ t: "shard_data", hash, version: held.version }, bytes);
  }

  /* ── worker path ──────────────────────────────────────────────── */

  async #trainWithWorker(
    round: number,
    seed: string,
    startParams: Params,
  ): Promise<{ blob: Buffer; loss: number; tokens: number; samples: number; steps: number }> {
    const worker = this.worker;
    const config = this.runConfig;
    if (!worker || !config) throw new Error("no worker");

    const snapshot = serializeFloat(startParams, this.version);
    await worker.request(
      {
        t: "load_params",
        version: this.version,
        numel: snapshot.numel,
        tensors: snapshot.tensors,
        payload: snapshot.payload.toString("base64"),
      },
      ["loaded"],
      Math.max(120_000, this.runConfig?.roundTimeoutMs ?? 120_000),
    );

    const reply = await worker.request(
      {
        t: "round_start",
        round,
        seed,
        rank: this.index,
        shard: { start: this.shard.start, end: this.shard.end },
        seqLen: config.seqLen,
        innerSteps: config.innerSteps,
        batchSize: config.batchSize,
        lrInner: config.lrInner,
        pseudogradient: { topK: config.topK, format: "sparse-int8-topk-v1" },
      },
      ["update"],
      Math.max(60_000, config.roundTimeoutMs * 0.8),
    );

    const payload = String(reply["payload"] ?? "");
    if (payload === "") throw new Error("the worker sent an empty update");
    const blob = Buffer.from(payload, "base64");
    // Validate it before it reaches the wire: a bad blob must not be forwarded.
    decodeSparseAsParams(blob, this.spec);
    const stats = (reply["stats"] ?? {}) as Record<string, unknown>;
    return {
      blob,
      loss: Number(stats["loss"] ?? Number.NaN),
      tokens: Number(stats["tokens"] ?? 0),
      samples: Number(stats["samples"] ?? 0),
      steps: Number(stats["steps"] ?? config.innerSteps),
    };
  }

  async #pushParamsToWorker(): Promise<void> {
    const worker = this.worker;
    if (!worker || !this.params) return;
    const snapshot = serializeFloat(this.params, this.version);
    await worker.request(
      {
        t: "load_params",
        version: this.version,
        numel: snapshot.numel,
        tensors: snapshot.tensors,
        payload: snapshot.payload.toString("base64"),
      },
      ["loaded"],
      120_000,
    );
  }
}

/** Dense params from a sparse step blob, validated against the spec. */
function decodeSparseAsParams(blob: Buffer, spec: ModelSpec): Params {
  const decoded = decodeSparse(blob, { tensors: spec.tensors }, spec.numel);
  const params: Params = spec.tensors.map((tensor: TensorSpec, index: number) => {
    const shape: Shape = [...tensor.shape];
    const size = shape.reduce((total, dim) => total * dim, 1);
    const data = new Float32Array(size);
    const sparse = decoded.tensors[index];
    if (sparse) {
      for (let i = 0; i < sparse.indices.length; i += 1) {
        data[sparse.indices[i] as number] = (sparse.values[i] as number) * sparse.scale;
      }
    }
    return { name: tensor.name, shape, data };
  });
  assertParamsMatchSpec(params, spec);
  return params;
}

