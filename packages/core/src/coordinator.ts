/**
 * The coordinator owns one run: admission, data shards, rounds, robust
 * aggregation, the outer step, consensus hashes, checkpoints and evaluation.
 *
 * It is trusted for correct aggregation and honest round scheduling. It never
 * holds a peer's data, and it only ever sees a bounded, sparse, int8 update.
 */
import path from "node:path";
import { aggregate, OuterOptimizer, type CandidateUpdate } from "./aggregation.ts";
import { assembleFromShards, CheckpointStore, type CheckpointManifest } from "./checkpoint.ts";
import { type RunConfig } from "./config.ts";
import {
  checkPin,
  createInvite,
  type Identity,
  type PinSet,
  type TrustStore,
  verifyInvite,
} from "./crypto.ts";
import type { Corpus } from "./dataset.ts";
import { decodeSparse, denseOf, encodeSparse, sparsify } from "./compression.ts";
import {
  cloneParams,
  type FloatSnapshot,
  type ModelSpec,
  type Params,
  paramsFitInFile,
  paramsHash,
  serializeFloat,
} from "./params.ts";
import { PeerServer, type Connection, type PeerInfo } from "./net.ts";
import { ReputationBook } from "./reputation.ts";
import type { RunPeerRecord } from "./run-types.ts";
import type { RunStore } from "./store.ts";
import type { NodeConfig } from "./config.ts";
import type { Telemetry } from "./telemetry.ts";
import type { JsonMessage } from "./protocol.ts";
import { planSnapshot } from "./snapshot.ts";
import { decideSchedule, detectCaps, type HostCaps } from "./scheduler.ts";
import type { TrainableModel } from "./reference-model.ts";
import { shardRanges } from "./dataset.ts";
import { challengeSeed, compareSpotCheck, pickAudits, type SpotCheckReport } from "./verification.ts";
import { formatBytes, median, nowMs, sha256hex, sleep, unb64, type Logger } from "./util.ts";

export interface CoordinatorOptions {
  identity: Identity;
  trust: TrustStore;
  nodeConfig: NodeConfig;
  runConfig: RunConfig;
  model: TrainableModel;
  spec: ModelSpec;
  params: Params;
  corpus: Corpus;
  store: RunStore;
  telemetry: Telemetry;
  log: Logger;
  round?: number;
  version?: number;
  velocity?: Params | null;
}

interface PeerSlot {
  record: RunPeerRecord;
  conn: Connection | null;
}

interface PendingUpdate {
  delta: Params;
  checksum: string;
  samples: number;
  tokens: number;
  loss: number;
  receivedAt: number;
  bytes: number;
}

interface OpenRound {
  round: number;
  seed: string;
  baseVersion: number;
  startParams: Params;
  deadline: number;
  expected: number;
  minimum: number;
  updates: Map<number, PendingUpdate>;
  onQuorum: (() => void) | null;
}

const MAX_ROUND_HISTORY = 500;

export class Coordinator {
  readonly identity: Identity;
  readonly trust: TrustStore;
  readonly nodeConfig: NodeConfig;
  readonly #model: TrainableModel;
  readonly spec: ModelSpec;
  readonly corpus: Corpus;
  readonly store: RunStore;
  readonly telemetry: Telemetry;
  readonly log: Logger;
  readonly runId: string;

  peers = new Map<number, PeerSlot>();
  #server: PeerServer | null = null;
  #reputation: ReputationBook;
  #outer: OuterOptimizer;
  #params: Params;
  #round: number;
  #version: number;
  #paramsHash = "";
  #config: RunConfig;
  #running = true;
  #loop: Promise<void> | null = null;
  #openRound: OpenRound | null = null;
  #audits = new Map<
    string,
    { peerIndex: number; checksum: string; resolve: (ok: boolean | null) => void }
  >();
  #evalStop: (() => void) | null = null;
  #shardWaiters = new Map<string, (bytes: Buffer | null) => void>();
  #evalWaiter: ((report: { loss: number; samples: number }) => void) | null = null;
  #caps: HostCaps | null = null;
  #pins: PinSet = {};
  #stopped = false;

  constructor(options: CoordinatorOptions) {
    this.identity = options.identity;
    this.trust = options.trust;
    this.nodeConfig = options.nodeConfig;
    this.#model = options.model;
    this.spec = options.spec;
    this.corpus = options.corpus;
    this.store = options.store;
    this.telemetry = options.telemetry;
    this.log = options.log;
    this.runId = options.store.runId;

    this.#config = options.runConfig;
    this.#params = cloneParams(options.params);
    this.#round = options.round ?? 0;
    this.#version = options.version ?? 0;
    this.#paramsHash = paramsHash(this.#params);
    this.#outer = new OuterOptimizer(this.#config.outerLr, this.#config.outerMomentum);
    if (options.velocity) this.#outer.restore(options.velocity);
    this.#reputation = new ReputationBook(this.store.reputationFile());

    for (const record of this.store.state.peers) {
      this.peers.set(record.index, { record, conn: null });
      this.#pins[record.nodeId] = record.ed;
    }

    this.telemetry.arch = this.spec.arch;
    this.telemetry.spec = this.spec;
    this.telemetry.specHash = this.store.state.specHash || sha256hex(JSON.stringify(this.spec));
    this.telemetry.config = this.#config;
    this.telemetry.round = this.#round;
    this.telemetry.version = this.#version;
    this.telemetry.paramsHash = this.#paramsHash;
    this.telemetry.status = "coordinator";
  }

  get round(): number {
    return this.#round;
  }

  get version(): number {
    return this.#version;
  }

  get params(): Params {
    return this.#params;
  }

  get config(): RunConfig {
    return this.#config;
  }

  get listening(): string | null {
    const port = this.store.state.port;
    return port > 0 ? `0.0.0.0:${port}` : null;
  }

  /** Start the listener and the round loop. */
  async start(port?: number): Promise<{ port: number }> {
    this.#reputation = await ReputationBook.load(this.store.reputationFile());
    this.#caps = await detectCaps().catch(() => null);

    const server = new PeerServer({
      host: this.nodeConfig.bindHost,
      port: port ?? this.nodeConfig.listenPort,
      identity: this.identity,
      trust: this.trust,
      pins: this.#pins,
      purpose: "join",
      maxConns: this.nodeConfig.maxConns,
      maxConnsPerIp: this.nodeConfig.maxConnsPerIp,
      handshakeTimeoutMs: this.nodeConfig.handshakeTimeoutMs,
      bandwidthKbps: this.nodeConfig.bandwidthKbps,
      onConnection: (connection) => this.#accept(connection),
    });
    const { port: bound } = await server.listen();
    this.#server = server;

    this.store.state.port = bound;
    this.store.state.status = "running";
    this.store.state.specHash = this.telemetry.specHash;
    // A model too large for params.bin starts in a signed checkpoint, so a
    // crash before the first round still resumes at version 0.
    await this.#savePayload(false);
    if (this.#needsCheckpoint() && !(await this.#ensureCheckpointAtVersion())) {
      throw new Error(`the run cannot start: no checkpoint at v${this.#version}`);
    }
    await this.store.save();

    this.log.info("coordinator listening", { runId: this.runId, port: bound, round: this.#round });
    this.#loop = this.#roundLoop();
    return { port: bound };
  }

  async stop(reason = "run stopped"): Promise<void> {
    this.#running = false;
    this.#stopped = true;
    for (const [, slot] of this.peers) {
      slot.conn?.send({ t: "bye", reason });
      slot.conn?.close(reason);
    }
    this.#openRound?.onQuorum?.();
    for (const audit of this.#audits.values()) audit.resolve(null);
    this.#audits.clear();
    this.#evalStop?.();
    await Promise.race([
      this.#server?.close().catch(() => undefined) ?? Promise.resolve(),
      sleep(2000),
    ]);
    await Promise.race([this.#loop?.catch(() => undefined) ?? Promise.resolve(), sleep(2000)]);
    // A model too large for params.bin is only in signed checkpoints, so
    // stopping must leave a checkpoint at the version state.json will name.
    // Refuse a clean stop rather than mark a run done with no weights.
    if (this.#needsCheckpoint() && !(await this.#ensureCheckpointAtVersion())) {
      throw new Error(`the run cannot stop cleanly: no checkpoint at v${this.#version}`);
    }
    await this.#savePayload(false);
    this.store.state.status = "done";
    await this.store.save();
    await this.#reputation.save();
    this.log.info("coordinator stopped", { runId: this.runId, round: this.#round, reason });
  }

  status(): Record<string, unknown> {
    return {
      role: "coordinator",
      runId: this.runId,
      round: this.#round,
      version: this.#version,
      paramsHash: this.#paramsHash,
      port: this.store.state.port,
      peers: [...this.peers.values()].map((slot) => ({
        index: slot.record.index,
        nodeId: slot.record.nodeId,
        name: slot.record.name,
        state: slot.record.state,
        connected: slot.conn !== null && !slot.conn.closed,
        shard: slot.record.shard,
        samples: slot.record.samples,
      })),
      config: this.#config,
      spec: this.spec,
      paramsBytes: serializeFloat(this.#params, this.#version).payload.length,
      reputation: this.#reputation.snapshot(),
    };
  }

  /* ── admission ─────────────────────────────────────────────────── */

  async #accept(connection: Connection): Promise<void> {
    connection.on({
      onMessage: (message) => {
        void this.#onMessage(connection, message);
      },
      onBlob: (header, blob) => {
        void this.#onBlob(connection, header, blob);
      },
      onClose: () => this.#onClose(connection),
    });
    await connection.pump();
  }

  async #onMessage(connection: Connection, message: JsonMessage): Promise<void> {
    try {
      switch (message.t) {
        case "join":
          await this.#onJoin(connection, message);
          return;
        case "heartbeat": {
          this.#touch(connection);
          connection.send({ t: "heartbeat_ok", round: this.#round, state: "running" });
          return;
        }
        case "peers_request": {
          connection.send({ t: "peers_list", peers: this.#peerList() });
          return;
        }
        case "params_request":
        case "resync": {
          this.#sendSnapshot(connection, this.#version, this.#params);
          if (message.t === "resync") {
            this.log.warn("peer asked to resync", {
              peer: connection.peer.nodeId.slice(0, 12),
              reason: String(message["reason"] ?? ""),
            });
          }
          return;
        }
        case "eval_report": {
          if (this.#evalWaiter) {
            this.#evalWaiter({
              loss: Number(message["loss"] ?? 0),
              samples: Number(message["samples"] ?? 0),
            });
          }
          return;
        }
        case "spotcheck_result": {
          const challenge = String(message["challenge"] ?? "");
          const audit = this.#audits.get(challenge);
          if (!audit) return;
          const report = message["report"] as SpotCheckReport | undefined;
          const ok = report
            ? compareSpotCheck(
                report,
                { checksum: audit.checksum, norm: Number(message["norm"] ?? 0) },
              ).ok
            : false;
          audit.resolve(ok);
          this.#audits.delete(challenge);
          return;
        }
        case "shard_get": {
          const hash = String(message["hash"] ?? "");
          await this.#sendShard(connection, hash);
          return;
        }
        case "bye": {
          const index = this.#indexOf(connection.peer);
          if (index !== null) {
            const slot = this.peers.get(index);
            if (slot) {
              slot.record.state = "left";
              slot.conn = null;
              this.telemetry.peer(index).state = "left";
            }
          }
          this.#reassignShards();
          await this.store.save();
          connection.close("peer left");
          return;
        }
        case "error": {
          this.log.warn("peer reported an error", {
            peer: connection.peer.nodeId.slice(0, 12),
            code: String(message["code"] ?? ""),
            message: String(message["message"] ?? ""),
          });
          return;
        }
        default:
          connection.send({ t: "error", code: "bad_frame", message: `unknown message ${message.t}`, fatal: false });
      }
    } catch (error) {
      this.log.error("failed to handle a message", {
        peer: connection.peer.nodeId.slice(0, 12),
        error: (error as Error).message,
      });
      connection.send({ t: "error", code: "internal", message: "message failed", fatal: false });
    }
  }

  async #onJoin(connection: Connection, message: JsonMessage): Promise<void> {
    const reject = (code: string, text: string): void => {
      connection.send({ t: "join_err", code, message: text });
      this.log.warn("refused a join", { code, nodeId: connection.peer.nodeId.slice(0, 12) });
    };

    if (message["runId"] !== this.runId) {
      reject("bad_invite", "that run id does not match this coordinator");
      return;
    }

    const nodeId = connection.peer.nodeId;
    const invite = String(message["invite"] ?? "");
    const checked = verifyInvite(this.store.secret, invite, nodeId);
    if (!checked.ok) {
      reject("bad_invite", checked.reason ?? "invalid invite token");
      return;
    }

    if (this.trust.isBanned(nodeId) || this.#reputation.isBanned(this.#indexOf(connection.peer) ?? -1)) {
      reject("unknown_peer", "this node is banned for the run");
      return;
    }

    const specHash = String(message["specHash"] ?? "");
    const expectedSpec = sha256hex(JSON.stringify(this.spec));
    if (specHash !== "" && specHash !== expectedSpec) {
      reject("spec_mismatch", "the model description does not match this run");
      return;
    }

    const hashes = Array.isArray(message["datasetHashes"]) ? (message["datasetHashes"] as unknown[]) : [];
    if (hashes.length > 0 && !hashes.map(String).includes(this.corpus.sha256)) {
      reject("dataset_mismatch", "this run does not train on that dataset");
      return;
    }

    if (checkPin(this.#pins, nodeId, unb64(connection.peer.ed)) === "mismatch") {
      reject("unknown_peer", "the pinned key for this node changed");
      return;
    }

    let slot = [...this.peers.values()].find((entry) => entry.record.nodeId === nodeId);
    if (!slot) {
      const index = this.store.state.nextIndex;
      this.store.state.nextIndex += 1;
      const record: RunPeerRecord = {
        index,
        nodeId,
        ed: connection.peer.ed,
        name: String(message["peerName"] ?? `peer-${index}`).slice(0, 48),
        addr: connection.peer.addr,
        state: "active",
        shard: { start: 0, end: 0 },
        joinedRound: this.#round,
        lastSeen: nowMs(),
        samples: 0,
        device: String((message["caps"] as { gpu?: string } | undefined)?.gpu ?? "cpu"),
      };
      slot = { record, conn: null };
      this.peers.set(index, slot);
      this.store.state.peers.push(record);
    }

    slot.record.state = "active";
    slot.record.addr = connection.peer.addr;
    slot.conn = connection;
    this.#pins[nodeId] = connection.peer.ed;

    const index = slot.record.index;
    const peerTelemetry = this.telemetry.peer(index, {
      nodeId,
      name: slot.record.name,
      addr: connection.peer.addr,
      device: slot.record.device,
      joinedRound: this.#round,
      state: "active",
    });
    peerTelemetry.state = "active";
    this.telemetry.emit("peer", { index, event: "joined", nodeId });

    this.#reassignShards();

    /* Snapshot what this peer must train from: the open round's start params,
       so the peer can apply the round result and stay bit-identical. */
    const snapshotVersion = this.#openRound?.baseVersion ?? this.#version;
    const snapshotParams = this.#openRound?.startParams ?? this.#params;
    const snapshotHash = paramsHash(snapshotParams);

    connection.send({
      t: "join_ok",
      runId: this.runId,
      peerIndex: index,
      config: this.#config,
      round: this.#openRound?.round ?? this.#round,
      paramsVersion: snapshotVersion,
      paramsHash: snapshotHash,
      peers: this.#peerList(index),
      shard: slot.record.shard,
      corpusBytes: this.corpus.length,
      spec: this.spec,
    });

    this.#sendSnapshot(connection, snapshotVersion, snapshotParams);
    await this.store.save();

    this.log.info("peer joined", {
      runId: this.runId,
      peer: index,
      name: slot.record.name,
      shard: slot.record.shard,
      peers: this.peers.size,
    });
  }

  #sendSnapshot(connection: Connection, version: number, params: Params): void {
    const snapshot: FloatSnapshot = serializeFloat(params, version);
    const plan = planSnapshot(snapshot, paramsHash(params));
    if (plan.start) connection.send(plan.start);
    for (const part of plan.chunks) connection.sendBlob(part.header, part.blob);
  }

  #peerList(except?: number): Array<Record<string, unknown>> {
    return [...this.peers.values()]
      .filter((slot) => slot.record.index !== except && slot.record.state === "active")
      .map((slot) => ({
        nodeId: slot.record.nodeId,
        index: slot.record.index,
        name: slot.record.name,
        reputation: this.#reputation.score(slot.record.index),
      }));
  }

  #shardFor(index: number): { start: number; end: number } {
    const active = this.#activeIndices();
    const position = Math.max(0, active.indexOf(index));
    const ranges = shardRanges(this.corpus.length, active.length);
    const range = ranges[position] ?? { start: 0, end: this.corpus.length };
    return { start: range.start, end: range.end };
  }

  /** Reassign every active peer's byte range; peers get a `shard_update`. */
  #reassignShards(): void {
    const active = this.#activeIndices();
    const ranges = shardRanges(this.corpus.length, active.length);
    active.forEach((index, position) => {
      const slot = this.peers.get(index);
      if (!slot) return;
      const range = ranges[position] as { start: number; end: number };
      slot.record.shard = { start: range.start, end: range.end };
      this.telemetry.peer(index).shard = slot.record.shard;
      slot.conn?.send({ t: "shard_update", shard: slot.record.shard, peers: active.length });
    });
  }

  #activeIndices(): number[] {
    return [...this.peers.values()]
      .filter((slot) => slot.record.state === "active")
      .map((slot) => slot.record.index)
      .sort((a, b) => a - b);
  }

  #indexOf(peer: PeerInfo): number | null {
    for (const [index, slot] of this.peers) {
      if (slot.record.nodeId === peer.nodeId) return index;
    }
    return null;
  }

  #touch(connection: Connection): void {
    const index = this.#indexOf(connection.peer);
    if (index === null) return;
    const slot = this.peers.get(index);
    if (!slot) return;
    slot.record.lastSeen = nowMs();
    this.telemetry.peer(index).lastSeen = slot.record.lastSeen;
  }

  #onClose(connection: Connection): void {
    const index = this.#indexOf(connection.peer);
    if (index === null) return;
    const slot = this.peers.get(index);
    if (!slot || slot.conn !== connection) return;
    slot.conn = null;
    slot.record.state = "stale";
    const summary = this.telemetry.peer(index);
    summary.state = "stale";
    this.telemetry.emit("peer", { index, event: "disconnected" });
    this.#openRound?.onQuorum?.();
    this.log.warn("peer disconnected", { peer: index, round: this.#round });
  }

  /* ── the round loop ────────────────────────────────────────────── */

  async #roundLoop(): Promise<void> {
    while (this.#running && !this.#stopped) {
      try {
        await this.#oneRound();
      } catch (error) {
        this.log.error("round failed", { error: (error as Error).message, round: this.#round });
        this.store.state.lastError = (error as Error).message;
        await sleep(1000);
      }
    }
  }

  async #oneRound(): Promise<void> {
    const schedule = this.#caps ? decideSchedule(this.#caps, this.nodeConfig) : { allowed: true, threads: 1, bandwidthKbps: 0 };
    if (!schedule.allowed) {
      this.log.info("coordinator is paused", { reason: schedule.reason });
      await sleep(Math.min(5000, this.#config.roundTimeoutMs));
      return;
    }

    const active = this.#activeIndices();
    if (active.length === 0) {
      // No peers yet: do not advance, or a joining peer could never catch up.
      await sleep(100);
      return;
    }

    this.#round += 1;
    const round = this.#round;
    const seed = sha256hex(`round|${this.runId}|${round}`).slice(0, 32);
    const startParams = cloneParams(this.#params);
    const deadline = nowMs() + this.#config.roundTimeoutMs;
    const minimum = Math.max(1, Math.ceil(active.length * this.#config.quorumPct));

    this.#openRound = {
      round,
      seed,
      baseVersion: this.#version,
      startParams,
      deadline,
      expected: active.length,
      minimum,
      updates: new Map(),
      onQuorum: null,
    };

    this.telemetry.round = round;
    this.telemetry.status = "training";
    this.telemetry.emit("status", { round, version: this.#version, accepted: 0 });

    const startedAt = nowMs();
    let updateBytes = 0;

    for (const index of active) {
      const slot = this.peers.get(index);
      slot?.conn?.send({
        t: "round_start",
        round,
        baseVersion: this.#version,
        paramsHash: this.#paramsHash,
        deadlineMs: this.#config.roundTimeoutMs,
        seed,
        config: this.#config,
      });
      this.telemetry.peer(index).rounds += 1;
    }

    // Wait for every active peer, not just a quorum: the quorum decides whether
    // the round may step, never whether it closes early. A slow peer costs the
    // deadline, and its work is not silently thrown away.
    const wait = this.#waitForRound(round, active.length, deadline);
    await wait;

    // `stop()` wakes the round so shutdown is prompt, but a round that is still
    // collecting updates when the run stops must not advance the run: the
    // checkpoint stop saves is the last committed version, not a half round.
    if (!this.#running || this.#stopped) return;

    const open = this.#openRound;
    this.#openRound = null;
    if (!open) return;

    /* Spot-check: an audited peer replays the round it claims to have trained,
       and its replay must score the checksum it sent. */
    await this.#runSpotChecks(open);

    const candidates: CandidateUpdate[] = [];
    for (const [index, pending] of open.updates) {
      candidates.push({
        peerIndex: index,
        delta: pending.delta,
        samples: pending.samples,
        reputation: this.#reputation.score(index),
      });
    }

    const result = aggregate(candidates, {
      spec: this.spec,
      config: this.#config.verification,
      minAccepted: minimum,
    });

    for (const rejected of result.rejected) {
      this.#reputation.recordRejected(rejected.peerIndex, rejected.reason);
      const banned = this.#reputation.strike(rejected.peerIndex, rejected.reason);
      const summary = this.telemetry.peer(rejected.peerIndex);
      summary.rejected += 1;
      summary.strikes += 1;
      summary.reputation = this.#reputation.score(rejected.peerIndex);
      summary.lastReject = rejected.reason;
      if (banned) {
        summary.state = "banned";
        summary.banned = true;
        this.log.warn("peer banned", { peer: rejected.peerIndex, reason: rejected.reason });
      }
    }

    for (const index of result.accepted) {
      const summary = this.telemetry.peer(index);
      summary.accepted += 1;
      summary.reputation = this.#reputation.score(index);
      const agreement = result.agreement.get(index) ?? 0;
      this.#reputation.recordAccepted(index, Math.max(0, agreement));
      const slot = this.peers.get(index);
      if (slot) slot.record.state = "active";
    }

    let checkpoint = false;
    let evalLoss: number | null = null;
    let broadcastBytes = 0;

    if (result.mean.length > 0) {
      const denseStep = this.#outer.computeStep(result.mean);
      const compressed = sparsify(denseStep, this.#config.topK);
      const applied = denseOf(compressed.delta, this.spec);

      const bytes = encodeSparse(compressed.delta);
      broadcastBytes = bytes.length;

      this.#outer.applyStep(this.#params, applied);
      this.#version += 1;
      this.#paramsHash = paramsHash(this.#params);

      const meanLoss = median([...open.updates.values()].map((update) => update.loss));
      this.telemetry.loss = Number.isFinite(meanLoss) ? meanLoss : null;

      const header: JsonMessage = {
        t: "round_result",
        round,
        version: this.#version,
        paramsHash: this.#paramsHash,
        accepted: result.accepted,
        rejected: result.rejected.map((entry) => ({ index: entry.peerIndex, reason: entry.reason })),
        stats: { medianLoss: meanLoss, updates: open.updates.size, broadcast: bytes.length },
        format: "sparse-int8-topk-v1",
        numel: compressed.delta.numel,
        k: compressed.delta.k,
      };

      for (const slot of this.peers.values()) {
        if (slot.record.state !== "active" || !slot.conn) continue;
        slot.conn.sendBlob(header, bytes);
        this.telemetry.peer(slot.record.index).bytesOut += bytes.length;
      }

      updateBytes = [...open.updates.values()].reduce((total, update) => total + update.bytes, 0);

      this.log.info("round applied", {
        round,
        version: this.#version,
        accepted: result.accepted.length,
        rejected: result.rejected.length,
        broadcast: formatBytes(bytes.length),
        loss: this.telemetry.loss,
      });
    } else {
      const header: JsonMessage = {
        t: "round_result",
        round,
        version: this.#version,
        paramsHash: this.#paramsHash,
        accepted: [],
        rejected: result.rejected.map((entry) => ({ index: entry.peerIndex, reason: entry.reason })),
        stats: { updates: open.updates.size },
      };
      for (const slot of this.peers.values()) {
        if (slot.record.state === "active") slot.conn?.send(header);
      }
      this.log.warn("round produced no accepted update", {
        round,
        rejected: result.rejected.length,
        updates: open.updates.size,
      });
    }

    if (this.#config.evalEvery > 0 && round % this.#config.evalEvery === 0) {
      evalLoss = await this.#evaluate(round);
      if (evalLoss !== null) {
        this.telemetry.evalLoss = evalLoss;
        if (this.store.state.bestLoss === null || evalLoss < this.store.state.bestLoss) {
          this.store.state.bestLoss = evalLoss;
        }
      }
    }

    // A model above params.bin has no recoverable state unless every committed
    // version has a signed checkpoint, so it checkpoints every round. If that
    // fails, keep state at the last committed version instead of naming a
    // version with no weights; the next round retries.
    if (this.#needsCheckpoint()) {
      checkpoint = await this.#ensureCheckpointAtVersion();
      if (!checkpoint) {
        this.store.state.lastError = `round ${round}: no checkpoint at v${this.#version}`;
        this.log.error("round not committed without weights", {
          round,
          version: this.#version,
        });
        return;
      }
    } else if (this.#config.checkpointEvery > 0 && round % this.#config.checkpointEvery === 0) {
      checkpoint = await this.#checkpoint();
    }

    const summary = {
      round,
      version: this.#version,
      startedAt,
      endedAt: nowMs(),
      accepted: result.accepted,
      rejected: result.rejected.map((entry) => ({ index: entry.peerIndex, reason: entry.reason })),
      loss: this.telemetry.loss,
      evalLoss,
      paramsHash: this.#paramsHash,
      quorum: result.mean.length > 0,
      updateBytes,
      broadcastBytes,
      durationMs: nowMs() - startedAt,
      checkpoint,
    };
    this.telemetry.addRound(summary);
    if (this.telemetry.rounds.length > MAX_ROUND_HISTORY) {
      this.telemetry.rounds.splice(0, this.telemetry.rounds.length - MAX_ROUND_HISTORY);
    }

    this.store.state.round = round;
    this.store.state.version = this.#version;
    this.store.state.paramsHash = this.#paramsHash;
    this.store.state.evalLoss = evalLoss ?? this.store.state.evalLoss;
    this.store.state.peers = [...this.peers.values()].map((slot) => slot.record);
    // Write the payload first and the state last: state.json is the commit
    // point, so a crash cannot leave a state that points at older parameters.
    await this.#savePayload(false);
    await this.store.save();
    await this.#reputation.save();
  }

  /**
   * Save the payload before the state. Large models skip params.bin (it is too
   * big to write every round); resume then falls back to the signed checkpoint
   * at the state's version, so a crash point needs a checkpoint at that version.
   */
  async #savePayload(all: boolean): Promise<void> {
    if (all || this.#numelSmall()) await this.store.saveParams(this.#params);
    await this.store.saveVelocity(this.#outer.snapshot());
  }

  #numelSmall(): boolean {
    return paramsFitInFile(this.#params);
  }

  #needsCheckpoint(): boolean {
    return !this.#numelSmall();
  }

  /** Make sure the signed checkpoint for the in-memory version exists. */
  async #ensureCheckpointAtVersion(): Promise<boolean> {
    const checkpoints = new CheckpointStore(this.store.checkpointsDir());
    if ((await checkpoints.latestVersion(this.runId)) !== this.#version) {
      return this.#checkpoint();
    }
    return true;
  }

  async #waitForRound(round: number, minimum: number, deadline: number): Promise<void> {
    await new Promise<void>((resolve) => {
      const open = this.#openRound;
      if (!open || open.round !== round) {
        resolve();
        return;
      }
      open.onQuorum = resolve;
      const tick = (): void => {
        const current = this.#openRound;
        if (!current || current.round !== round) return;
        if (current.updates.size >= minimum || nowMs() >= deadline) {
          current.onQuorum = null;
          resolve();
        } else {
          const timer = setTimeout(tick, 25);
          timer.unref?.();
        }
      };
      const timer = setTimeout(tick, 25);
      timer.unref?.();
    });
  }

  /* ── updates ───────────────────────────────────────────────────── */

  async #onBlob(connection: Connection, header: JsonMessage, blob: Buffer): Promise<void> {
    if (header["t"] === "shard_data") {
      this.noteShard(String(header["hash"] ?? ""), blob);
      return;
    }
    if (header["t"] !== "update") return;
    const index = this.#indexOf(connection.peer);
    if (index === null) return;
    const slot = this.peers.get(index);
    if (!slot) return;
    const open = this.#openRound;
    const round = Number(header["round"] ?? 0);

    if (!open || open.round !== round) {
      connection.send({ t: "error", code: "round_closed", message: "that round is closed", fatal: false });
      return;
    }
    if (Number(header["baseVersion"] ?? -1) !== open.baseVersion) {
      connection.send({ t: "error", code: "round_closed", message: "wrong base version", fatal: false });
      return;
    }
    if (blob.length > this.#config.maxUpdateBytes) {
      connection.send({ t: "error", code: "quota", message: "update exceeds maxUpdateBytes", fatal: false });
      this.#reputation.strike(index, "oversized update");
      return;
    }

    let delta: Params;
    try {
      const sparse = decodeSparse(blob, this.spec, Number(header["numel"] ?? 0));
      delta = denseOf(sparse, this.spec);
    } catch (error) {
      connection.send({ t: "error", code: "bad_frame", message: (error as Error).message, fatal: false });
      this.#reputation.strike(index, "malformed update");
      return;
    }

    const stats = (header["stats"] ?? {}) as Record<string, unknown>;
    const pending: PendingUpdate = {
      delta,
      checksum: String(stats["checksum"] ?? ""),
      samples: Math.max(0, Number(stats["samples"] ?? 0)),
      tokens: Math.max(0, Number(stats["tokens"] ?? 0)),
      loss: Number(stats["loss"] ?? Number.NaN),
      receivedAt: nowMs(),
      bytes: blob.length,
    };

    if (!open.updates.has(index)) {
      open.updates.set(index, pending);
      slot.record.samples += pending.samples;
      slot.record.lastSeen = nowMs();
      const summary = this.telemetry.peer(index);
      summary.samples += pending.samples;
      summary.tokens += pending.tokens;
      summary.lastLoss = Number.isFinite(pending.loss) ? pending.loss : null;
      summary.bytesIn += blob.length;
      summary.lastSeen = nowMs();
      summary.state = "active";
      this.telemetry.bytesIn += blob.length;
      this.telemetry.emit("peer", { index, event: "update", samples: pending.samples });
    }

    if (open.updates.size >= open.expected) {
      open.onQuorum?.();
    }
  }

  async #runSpotChecks(open: OpenRound): Promise<void> {
    const pct = this.#config.verification.spotCheckPct;
    if (pct <= 0) return;
    const indices = [...open.updates.keys()];
    const picks = pickAudits(open.seed, open.round, indices, pct);
    if (picks.length === 0) return;

    for (const index of picks) {
      const pending = open.updates.get(index);
      if (!pending) continue;
      const challenge = challengeSeed(open.seed, open.round, index);
      const slot = this.peers.get(index);
      if (!slot?.conn) continue;

      const verdict = await new Promise<boolean | null>((resolve) => {
        const timer = setTimeout(() => resolve(null), Math.min(8000, this.#config.roundTimeoutMs));
        timer.unref?.();
        this.#audits.set(challenge, {
          peerIndex: index,
          checksum: pending.checksum,
          resolve: (ok) => {
            clearTimeout(timer);
            resolve(ok);
          },
        });
        slot.conn?.send({
          t: "spotcheck_request",
          challenge,
          round: open.round,
          seed: open.seed,
        });
      });

      this.#audits.delete(challenge);
      if (verdict === false) {
        this.#reputation.strike(index, "spot-check mismatch");
        open.updates.delete(index);
        const summary = this.telemetry.peer(index);
        summary.strikes += 1;
        summary.rejected += 1;
        summary.reputation = this.#reputation.score(index);
        summary.lastReject = "spot-check mismatch";
        this.log.warn("spot-check failed", { peer: index, round: open.round });
      } else if (verdict === true) {
        this.log.debug("spot-check passed", { peer: index, round: open.round });
      }
    }
  }

  /* ── evaluation and checkpoints ────────────────────────────────── */

  async #evaluate(round: number): Promise<number | null> {
    const seed = sha256hex(`eval|${this.runId}|${round}`).slice(0, 32);
    const waiters: Array<() => void> = [];
    const reports: Array<{ loss: number; samples: number }> = [];
    const stop = () => {
      for (const wake of waiters) wake();
      waiters.length = 0;
    };

    this.#evalWaiter = (report) => {
      if (report.samples > 0 && Number.isFinite(report.loss)) reports.push(report);
      if (reports.length >= this.#activeIndices().length) stop();
    };

    for (const slot of this.peers.values()) {
      slot.conn?.send({ t: "eval_request", version: this.#version, seed, round, maxSamples: 64 });
    }

    if (this.#activeIndices().length === 0) {
      this.#evalWaiter = null;
      return null;
    }

    await new Promise<void>((resolve) => {
      waiters.push(resolve);
      const timer = setTimeout(stop, Math.min(30_000, this.#config.roundTimeoutMs * 3));
      timer.unref?.();
      waiters.push(() => clearTimeout(timer));
      this.#evalStop = () => {
        clearTimeout(timer);
        stop();
      };
    });

    this.#evalStop = null;
    this.#evalWaiter = null;
    if (reports.length === 0) return null;
    const total = reports.reduce((sum, report) => sum + report.samples, 0);
    const loss = reports.reduce((sum, report) => sum + report.loss * report.samples, 0) / Math.max(1, total);
    this.log.info("evaluated", { round, loss, peers: reports.length, samples: total });
    return loss;
  }

  async #checkpoint(): Promise<boolean> {
    try {
      const store = new CheckpointStore(this.store.checkpointsDir());
      const specHash = this.telemetry.specHash;
      const holders = [...this.peers.values()].map((slot) => slot.record.nodeId);
      const { manifest } = await store.save({
        runId: this.runId,
        version: this.#version,
        params: this.#params,
        spec: this.spec,
        specHash,
        identity: this.identity,
        holders,
      });

      const announce: JsonMessage = {
        t: "checkpoint_announce",
        runId: this.runId,
        version: manifest.version,
        manifest,
        shards: manifest.shards.map((shard) => ({ hash: shard.hash, size: shard.size })),
      };
      for (const slot of this.peers.values()) slot.conn?.send(announce);

      this.telemetry.emit("checkpoint", {
        version: manifest.version,
        bytes: manifest.bytes,
        shards: manifest.shards.length,
      });
      this.log.info("checkpoint saved", {
        version: manifest.version,
        bytes: formatBytes(manifest.bytes),
        shards: manifest.shards.length,
      });
      return true;
    } catch (error) {
      this.log.error("checkpoint failed", { error: (error as Error).message });
      return false;
    }
  }

  async #sendShard(connection: Connection, hash: string): Promise<void> {
    if (!/^[0-9a-f]{64}$/.test(hash)) {
      connection.send({ t: "error", code: "bad_frame", message: "invalid shard hash", fatal: false });
      return;
    }
    const store = new CheckpointStore(this.store.checkpointsDir());
    const versions = await store.list(this.runId);
    const latest = versions[versions.length - 1];
    if (latest === undefined) return;
    const bytes = await store.readShard(this.runId, latest, hash);
    if (!bytes) return;
    connection.sendBlob({ t: "shard_data", hash, version: latest }, bytes);
  }

  /** Fetch a shard from peers (used when a local checkpoint shard is missing). */
  async #fetchShardFromPeers(hash: string): Promise<Buffer | null> {
    const attempts: Connection[] = [...this.peers.values()]
      .map((slot) => slot.conn)
      .filter((conn): conn is Connection => conn !== null);

    for (const connection of attempts) {
      const bytes = await new Promise<Buffer | null>((resolve) => {
        const timer = setTimeout(() => resolve(null), 3000);
        timer.unref?.();
        this.#shardWaiters.set(hash, (data) => {
          clearTimeout(timer);
          resolve(data);
        });
        connection.send({ t: "shard_get", hash });
      });
      this.#shardWaiters.delete(hash);
      if (bytes) return bytes;
    }
    return null;
  }

  /** Load a checkpoint, falling back to peer-hosted shards. */
  async loadCheckpoint(version: number): Promise<Params> {
    const store = new CheckpointStore(this.store.checkpointsDir());
    try {
      const loaded = await store.load(this.runId, version, this.spec);
      return loaded.params;
    } catch (error) {
      this.log.warn("local checkpoint is incomplete, asking peers", {
        error: (error as Error).message,
      });
    }

    const manifest = await import("./util.ts").then((u) =>
      u.readJson<CheckpointManifest | undefined>(
        path.join(store.versionDir(this.runId, version), "manifest.json"),
        undefined,
      ),
    );
    if (!manifest) throw new Error(`no checkpoint manifest for v${version}`);

    const shards = new Map<string, Buffer>();
    for (const shard of manifest.shards) {
      const local = await store.readShard(this.runId, version, shard.hash);
      const bytes = local ?? (await this.#fetchShardFromPeers(shard.hash));
      if (!bytes) throw new Error(`shard ${shard.hash} is unavailable`);
      shards.set(shard.hash, bytes);
    }
    return assembleFromShards(manifest, shards, this.spec);
  }

  /**
   * An invite for a node identity. The token is bound to the run and the node,
   * so a leaked run id alone admits nobody; share it over a channel you trust.
   */
  inviteFor(nodeId: string, ttlMs?: number): string {
    return createInvite(this.store.secret, this.runId, nodeId, ttlMs);
  }

  /** Adopt a shard_data blob from a peer (coordinator-side waiter). */
  noteShard(hash: string, bytes: Buffer): void {
    this.#shardWaiters.get(hash)?.(bytes);
  }
}
