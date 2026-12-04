/**
 * The node daemon: one process that owns identity, trust, policy and either a
 * coordinator run, a peer, or neither (an idle node with a dashboard).
 *
 * `alphaai node start` runs this. `alphaai run create` and `alphaai run join` configure
 * it. The desktop app talks to the loopback API this daemon serves.
 */
import fsp from "node:fs/promises";
import path from "node:path";
import { WorkerBridge } from "./bridge.ts";
import { CheckpointStore } from "./checkpoint.ts";
import type { Config, RunConfig } from "./config.ts";
import { DEFAULT_RUN, deepMerge, loadConfig, validateConfig } from "./config.ts";
import { Coordinator } from "./coordinator.ts";
import { type Identity, loadIdentity, TrustStore } from "./crypto.ts";
import { Corpus } from "./dataset.ts";
import { PeerClient } from "./peer.ts";
import { createReferenceModel, initReference, referenceSpec } from "./reference-model.ts";
import { workerPlaceholderModel } from "./daemon-model.ts";
import type { TrainableModel } from "./reference-model.ts";
import {
  deserializeFloat,
  paramsHash,
  type FloatSnapshot,
  type ModelSpec,
  type Params,
  specHash,
} from "./params.ts";
import { startUiServer, type UiHandle } from "./server.ts";
import { RunStore, runsDir } from "./store.ts";
import { Telemetry } from "./telemetry.ts";
import { Logger, nowMs, uuid, alphaaiHome } from "./util.ts";

export interface DaemonOptions {
  config?: Config;
  log?: Logger;
}

export interface CreateRunOptions {
  corpusPath: string;
  runId?: string;
  config?: Partial<RunConfig>;
  port?: number;
  uiPort?: number;
}

export interface JoinRunOptions {
  host: string;
  port: number;
  runId: string;
  invite: string;
  corpusPath: string;
}

export interface DaemonStatus {
  role: "idle" | "coordinator" | "peer";
  nodeId: string;
  nodeName: string;
  uiUrl: string | null;
  runId: string | null;
  coordinator: Coordinator | null;
  peer: PeerClient | null;
  telemetry: Telemetry | null;
}

export class Daemon {
  readonly config: Config;
  readonly log: Logger;
  readonly identity: Identity;
  readonly trust: TrustStore;

  coordinator: Coordinator | null = null;
  peer: PeerClient | null = null;
  telemetry: Telemetry | null = null;
  worker: WorkerBridge | null = null;
  #ui: UiHandle | null = null;
  #startedAt = nowMs();
  #corpora = new Map<string, Corpus>();

  private constructor(config: Config, identity: Identity, trust: TrustStore, log: Logger) {
    this.config = config;
    this.identity = identity;
    this.trust = trust;
    this.log = log;
  }

  static async create(options: DaemonOptions = {}): Promise<Daemon> {
    const config = options.config ?? (await loadConfig());
    const errors = validateConfig(config);
    if (errors.length > 0) throw new Error(`invalid config:\n  ${errors.join("\n  ")}`);
    const identity = await loadIdentity();
    const trust = await TrustStore.load();
    const log = options.log ?? new Logger("alphaai", config.node.logLevel, path.join(alphaaiHome(), "alphaai.log"));
    return new Daemon(config, identity, trust, log);
  }

  get nodeId(): string {
    return this.identity.nodeId;
  }

  get nodeName(): string {
    return this.config.node.name || `alphaai-${this.identity.fingerprint()}`;
  }

  get uiUrl(): string | null {
    return this.#ui?.url ?? null;
  }

  get role(): DaemonStatus["role"] {
    if (this.coordinator) return "coordinator";
    if (this.peer) return "peer";
    return "idle";
  }

  /** Start the dashboard. Idle nodes still get one, to create or join a run. */
  async startUi(port?: number): Promise<UiHandle> {
    if (this.#ui) return this.#ui;
    this.#ui = await startUiServer({
      log: this.log.withScope("ui"),
      host: "127.0.0.1",
      port: port ?? this.config.node.uiPort,
      source: {
        snapshot: () => this.status(),
        telemetry: this.telemetry ?? undefined,
        join: async (request) => {
          if (!request.data) throw new Error("a corpus path is required to join");
          const result = await this.join({
            host: request.host,
            port: request.port,
            runId: request.runId,
            invite: request.invite,
            corpusPath: request.data,
          });
          return result;
        },
        createRun: async (request) => {
          if (!request.data) throw new Error("a corpus path is required");
          const result = await this.createRun({ corpusPath: request.data });
          return result;
        },
        invite: async (nodeId) => ({ invite: this.invite(nodeId) }),
        stop: async () => {
          await this.stop();
        },
      },
    });
    return this.#ui;
  }

  /** Create and own a run: this node becomes the coordinator. */
  async createRun(options: CreateRunOptions): Promise<{
    runId: string;
    port: number;
    paramsHash: string;
    specHash: string;
    uiUrl: string | null;
  }> {
    if (this.coordinator || this.peer) throw new Error("this node is already in a run");

    const corpus = await this.#corpus(options.corpusPath);
    // Both the daemon's defaults and the command's overrides apply, with the
    // command winning: a run inherits the machine's configured hyperparameters.
    const runConfig = this.#runConfig({ ...this.config.run, ...(options.config ?? {}) });
    const runId = options.runId ?? uuid();

    // A run pins one model. With a PyTorch worker that model is the worker's,
    // and the worker's deterministic initialisation is the run's weights.
    const model = this.config.node.workerCommand.trim() !== ""
      ? await this.#bootWorker(runId)
      : (() => {
          const reference = {
            vocab: corpus.vocabSize,
            contextLength: Math.max(2, Math.min(runConfig.seqLen, 64)),
            hidden: runConfig.reference.hidden,
            embed: runConfig.reference.embed,
          };
          return {
            model: createReferenceModel(reference),
            params: initReference(reference, `${runId}|init`),
            spec: referenceSpec(reference),
          };
        })();
    const spec = model.spec;

    const store = await RunStore.create(runsDir(), {
      runId,
      model: { arch: spec.arch, spec },
      config: runConfig,
      port: options.port ?? this.config.node.listenPort,
    });
    store.state.specHash = specHash(spec);
    store.state.paramsHash = "";

    const params = model.params;
    const telemetry = new Telemetry(runId, this.nodeName, "coordinator");
    const coordinator = new Coordinator({
      identity: this.identity,
      trust: this.trust,
      nodeConfig: this.config.node,
      runConfig,
      model: model.model,
      spec,
      params,
      corpus,
      store,
      telemetry,
      log: this.log.withScope(`run:${runId.slice(0, 8)}`),
    });

    const { port } = await coordinator.start(options.port ?? this.config.node.listenPort);
    store.state.paramsHash = paramsHash(params);
    await store.save();
    await this.recordCorpus(runId, options.corpusPath).catch(() => undefined);

    this.coordinator = coordinator;
    this.telemetry = telemetry;
    await this.startUi(options.uiPort);

    this.log.info("run created", {
      runId,
      port,
      ui: this.uiUrl,
      corpus: corpus.file,
      corpusSha: corpus.sha256.slice(0, 12),
      numel: spec.numel,
    });

    return {
      runId,
      port,
      paramsHash: paramsHash(params),
      specHash: store.state.specHash,
      uiUrl: this.uiUrl,
    };
  }

  /** Join an existing run as a peer; the local shard never leaves this machine. */
  async join(options: JoinRunOptions): Promise<{
    runId: string;
    peerIndex: number;
    version: number;
    paramsHash: string;
    uiUrl: string | null;
  }> {
    if (this.coordinator) throw new Error("this node owns a run; stop it before joining another");
    if (this.peer) throw new Error("this node is already in a run");

    const corpus = await this.#corpus(options.corpusPath);

    if (this.config.node.workerCommand.trim() !== "") {
      this.#spawnWorker();
      // The worker must build the same model the run pinned before it can load
      // the coordinator's parameters into it.
      await this.#bootWorker(options.runId);
    }

    const telemetry = new Telemetry(options.runId, this.nodeName, "peer");
    const peer = new PeerClient({
      identity: this.identity,
      trust: this.trust,
      nodeConfig: this.config.node,
      model: createReferenceModel({
        vocab: corpus.vocabSize,
        contextLength: 8,
        hidden: 32,
        embed: 8,
      }),
      corpus,
      log: this.log.withScope(`peer:${options.runId.slice(0, 8)}`),
      telemetry,
      worker: this.worker,
    });

    await peer.join({
      host: options.host,
      port: options.port,
      runId: options.runId,
      invite: options.invite,
    });

    this.peer = peer;
    this.telemetry = telemetry;
    await this.startUi();

    this.log.info("joined a run", {
      runId: options.runId,
      peer: peer.index,
      version: peer.version,
      ui: this.uiUrl,
    });

    return {
      runId: peer.runId,
      peerIndex: peer.index,
      version: peer.version,
      paramsHash: peer.paramsHash,
      uiUrl: this.uiUrl,
    };
  }

  /** Spawn the configured worker once, with restart-on-crash. */
  #spawnWorker(): WorkerBridge {
    if (this.worker) return this.worker;
    this.worker = WorkerBridge.spawn({
      command: this.config.node.workerCommand,
      cwd: process.cwd(),
      log: this.log.withScope("worker"),
      restart: this.config.node.restartWorker,
      onEvent: (event) => {
        if (event.type === "error" || event.type === "log") {
          this.log.debug("worker", { message: String(event.message["message"] ?? event.message.t) });
        }
      },
    });
    this.log.info("worker spawned", { pid: this.worker.pid, command: this.config.node.workerCommand });
    return this.worker;
  }

  /**
   * Ask the worker for its model and its deterministic initial weights.
   *
   * The seed is the run id, so the coordinator and every peer build exactly the
   * same model; this is the run's pinned spec.
   */
  async #bootWorker(runId: string): Promise<{
    model: TrainableModel;
    params: Params;
    spec: ModelSpec;
  }> {
    const bridge = this.#spawnWorker();
    const ready = await bridge.request({ t: "init", seed: `${runId}|init` }, ["ready"], 600_000);

    const tensors = (ready["tensors"] ?? []) as FloatSnapshot["tensors"];
    if (!Array.isArray(tensors) || tensors.length === 0) {
      throw new Error("the worker returned no model");
    }
    const spec: ModelSpec = {
      arch: String(ready["arch"] ?? "transformer"),
      tensors: tensors.map((tensor) => ({ name: tensor.name, shape: tensor.shape })),
      numel: Number(ready["numel"] ?? 0),
    };
    const payload = Buffer.from(String(ready["payload"] ?? ""), "base64");
    const params = deserializeFloat(
      { format: "fp32", version: 0, numel: spec.numel, tensors, payload },
      spec,
    );
    const hash = String(ready["paramsHash"] ?? paramsHash(params));
    this.log.info("worker model pinned", {
      arch: spec.arch,
      tensors: spec.tensors.length,
      numel: spec.numel,
      paramsHash: hash.slice(0, 12),
      device: String(ready["device"] ?? "?"),
    });

    return { model: workerPlaceholderModel(spec), params, spec };
  }

  /** An invite token for a peer identity; `alphaai id` prints the node id. */
  invite(nodeId: string, ttlMs?: number): string {
    if (!this.coordinator) throw new Error("this node does not own a run");
    if (!/^[0-9a-f]{64}$/.test(nodeId)) throw new Error("a node id is 64 hex characters");
    return this.coordinator.inviteFor(nodeId, ttlMs);
  }

  /** Resume the coordinator for an existing run from its store + checkpoint. */
  async resume(runId: string): Promise<{ round: number; version: number }> {
    if (this.coordinator || this.peer) throw new Error("this node is already in a run");
    const dir = RunStore.dirFor(runId);
    const store = await RunStore.open(dir);
    const spec = store.state.spec;
    let params = await store.loadParams(spec);
    if (!params) {
      // A model too large for params.bin lives on disk only as signed
      // checkpoint shards. Load the checkpoint at the version the state
      // commits to, not the newest one: a crash after checkpoint vN but before
      // state vN leaves a newer checkpoint that must not win over vN-1.
      const checkpoints = new CheckpointStore(store.checkpointsDir());
      const version = store.state.version;
      try {
        params = (await checkpoints.load(runId, version, spec)).params;
      } catch (error) {
        throw new Error(
          `run ${runId} crashed between checkpoints: no checkpoint at v${version} (${(error as Error).message})`,
        );
      }
    }
    const velocity = await store.loadVelocity(spec);
    // Version 0 has no outer momentum yet (the optimizer has never stepped),
    // so only a run that already moved must still have its momentum.
    if (!velocity && store.state.version > 0) {
      throw new Error(`run ${runId} has no saved momentum to resume from`);
    }
    const restoredHash = paramsHash(params);
    if (store.state.paramsHash !== "" && restoredHash !== store.state.paramsHash) {
      // A torn write would otherwise resume older parameters under a newer round.
      throw new Error(`run ${runId} has a torn checkpoint: its parameters do not match its state`);
    }

    if (this.config.node.workerCommand.trim() !== "") {
      const workerModel = await this.#bootWorker(runId);
      // The worker starts from its deterministic init; hand it the saved weights.
      const snapshot = await import("./params.ts").then((m) => m.serializeFloat(params as Params, store.state.version));
      await this.worker?.request(
        {
          t: "load_params",
          version: store.state.version,
          numel: snapshot.numel,
          tensors: snapshot.tensors,
          payload: snapshot.payload.toString("base64"),
        },
        ["loaded"],
        600_000,
      );
      params = workerModel.params;
    }

    const contextLength = Math.max(2, Math.min(store.state.config.seqLen, 64));
    const corpusPath = await Daemon.corpusPathFor(runId);
    if (!corpusPath) throw new Error("resume needs the run's corpus path");
    const corpus = await this.#corpus(corpusPath);
    // Runs created before the reference dims were configurable keep theirs.
    const referenceConfig = store.state.config.reference ?? DEFAULT_RUN.reference;
    const reference = {
      vocab: corpus.vocabSize,
      contextLength,
      hidden: referenceConfig.hidden,
      embed: referenceConfig.embed,
    };

    const telemetry = new Telemetry(runId, this.nodeName, "coordinator");
    const coordinator = new Coordinator({
      identity: this.identity,
      trust: this.trust,
      nodeConfig: this.config.node,
      runConfig: store.state.config,
      model: createReferenceModel(reference),
      spec,
      params,
      corpus,
      store,
      telemetry,
      log: this.log.withScope(`run:${runId.slice(0, 8)}`),
      round: store.state.round,
      version: store.state.version,
      velocity,
    });

    const { port } = await coordinator.start(store.state.port || this.config.node.listenPort);
    this.coordinator = coordinator;
    this.telemetry = telemetry;
    await this.startUi();
    this.log.info("run resumed", { runId, port, round: store.state.round, version: store.state.version });
    return { round: store.state.round, version: store.state.version };
  }

  status(): Record<string, unknown> {
    const telemetry = this.telemetry?.snapshot() ?? null;
    return {
      role: this.role,
      nodeId: this.nodeId,
      nodeName: this.nodeName,
      uptimeMs: nowMs() - this.#startedAt,
      uiUrl: this.uiUrl,
      runId: this.coordinator?.runId ?? this.peer?.runId ?? null,
      round: this.coordinator?.round ?? this.peer?.round ?? 0,
      version: this.coordinator?.version ?? this.peer?.version ?? 0,
      coordinator: this.coordinator?.status() ?? null,
      peer: this.peer?.snapshot() ?? null,
      worker: this.worker ? { alive: this.worker.alive, pid: this.worker.pid } : null,
      telemetry,
      config: this.config,
    };
  }

  async stop(): Promise<void> {
    this.log.info("daemon stopping");
    await this.coordinator?.stop().catch(() => undefined);
    await this.peer?.stop().catch(() => undefined);
    this.coordinator = null;
    this.peer = null;
    this.worker?.close();
    this.worker = null;
    await this.#ui?.close().catch(() => undefined);
    this.#ui = null;
    await this.trust.save().catch(() => undefined);
  }

  async #corpus(file: string): Promise<Corpus> {
    const resolved = path.resolve(file);
    const cached = this.#corpora.get(resolved);
    if (cached) return cached;
    const corpus = await Corpus.load(resolved);
    this.#corpora.set(resolved, corpus);
    return corpus;
  }

  #runConfig(over: Partial<RunConfig> | undefined): RunConfig {
    const merged = deepMerge(DEFAULT_RUN, over ?? {});
    merged.verification = { ...DEFAULT_RUN.verification, ...(over?.verification ?? {}) };
    return merged;
  }

  /** Save the corpus path next to the run so a later resume can find it. */
  async recordCorpus(runId: string, corpusPath: string): Promise<void> {
    const dir = RunStore.dirFor(runId);
    await fsp.writeFile(path.join(dir, "corpus.txt"), path.resolve(corpusPath), { mode: 0o600 });
  }

  /** Load the corpus path a run was created with, if it was recorded. */
  static async corpusPathFor(runId: string): Promise<string | null> {
    const dir = RunStore.dirFor(runId);
    const text = await fsp
      .readFile(path.join(dir, "corpus.txt"), "utf8")
      .catch(() => null);
    return text?.trim() || null;
  }
}
