/**
 * Crash-safe run state.
 *
 * The coordinator's state lives in `~/.alphaai/runs/<runId>/`:
 *
 *   state.json          the run: spec, config, round, version, peers
 *   secret              32 bytes, the run secret for invite tokens (0600)
 *   params.json/.bin    the coordinator's canonical fp32 parameters, lossless
 *   velocity.json/.bin  outer Nesterov momentum, for resume
 *   reputation.json     per-run reputation book
 *   run.log             JSON-lines log
 *   checkpoints/        sharded, signed checkpoints
 *
 * A peer's local copy lives in `~/.alphaai/peers/<runId>/`, so a daemon restart
 * resumes from the last round it applied instead of retraining from scratch.
 */
import fsp from "node:fs/promises";
import path from "node:path";
import type { RunConfig } from "./config.ts";
import {
  deserializeFloat,
  type FloatSnapshot,
  type ModelSpec,
  type Params,
  serializeFloat,
  type Shape,
} from "./params.ts";
import type { RunState } from "./run-types.ts";
import {
  ensureDir,
  nowMs,
  readJson,
  uuid,
  alphaaiHome,
  writeJson,
  writeFileAtomic,
} from "./util.ts";

export function runsDir(): string {
  return path.join(alphaaiHome(), "runs");
}

export function peersDir(): string {
  return path.join(alphaaiHome(), "peers");
}

export interface CreateRunInput {
  runId?: string;
  model: { arch: string; spec: ModelSpec };
  config: RunConfig;
  port: number;
}

export class RunStore {
  readonly dir: string;
  readonly runId: string;
  state: RunState;
  /** The run secret: only the coordinator has it. Created with the run. */
  readonly secret: Buffer;

  private constructor(dir: string, runId: string, state: RunState, secret: Buffer) {
    this.dir = dir;
    this.runId = runId;
    this.state = state;
    this.secret = secret;
  }

  static async create(baseDir: string, input: CreateRunInput): Promise<RunStore> {
    const runId = input.runId ?? uuid();
    const dir = path.join(baseDir, runId);
    await ensureDir(dir);
    const secret = (await import("node:crypto")).randomBytes(32);

    const state: RunState = {
      runId,
      createdAt: nowMs(),
      status: "running",
      arch: input.model.arch,
      spec: input.model.spec,
      specHash: "",
      config: input.config,
      round: 0,
      version: 0,
      paramsHash: "",
      peers: [],
      nextIndex: 0,
      port: input.port,
      evalLoss: null,
      bestLoss: null,
    };

    const store = new RunStore(dir, runId, state, secret);
    await writeFileAtomic(path.join(dir, "secret"), secret, 0o600);
    return store;
  }

  static async open(dir: string): Promise<RunStore> {
    const resolved = path.resolve(dir);
    const state = await readJson<RunState | undefined>(path.join(resolved, "state.json"), undefined);
    if (!state) throw new Error(`no run state in ${resolved}`);
    // `create` writes the raw 32 bytes (0600), not base64: reading them as
    // base64 would silently mint invites with a different secret, so a CLI
    // invite — or any invite minted after `run resume` — would be rejected.
    const secret = await fsp.readFile(path.join(resolved, "secret")).catch(() => null);
    if (!secret || secret.length !== 32) {
      throw new Error(`run ${state.runId} has no 32-byte secret`);
    }
    return new RunStore(resolved, state.runId, state, secret);
  }

  static dirFor(runId: string): string {
    return path.join(runsDir(), runId);
  }

  async save(): Promise<void> {
    await writeJson(path.join(this.dir, "state.json"), this.state);
  }

  async saveParams(params: Params): Promise<void> {
    const snapshot = serializeFloat(params, this.state.version);
    await writeJson(path.join(this.dir, "params.json"), {
      format: snapshot.format,
      version: snapshot.version,
      numel: snapshot.numel,
      tensors: snapshot.tensors,
    });
    await writeFileAtomic(path.join(this.dir, "params.bin"), snapshot.payload);
  }

  async loadParams(spec: ModelSpec): Promise<Params | null> {
    const meta = await readJson<Omit<FloatSnapshot, "payload"> | undefined>(
      path.join(this.dir, "params.json"),
      undefined,
    );
    if (!meta) return null;
    const payload = await import("node:fs/promises").then((fsp) =>
      fsp.readFile(path.join(this.dir, "params.bin")).catch(() => null),
    );
    if (payload === null) return null;
    return deserializeFloat({ ...meta, format: "fp32", payload }, spec);
  }

  async saveVelocity(velocity: Params | null): Promise<void> {
    if (!velocity) return;
    const snapshot = serializeFloat(velocity, this.state.version);
    const current = await readJson<Omit<FloatSnapshot, "payload"> | undefined>(
      path.join(this.dir, "velocity.json"),
      undefined,
    );
    // Only move forward. Restoring older state must not rotate the newer
    // momentum into the previous slot, or the state's own generation is lost.
    if (current && current.version < snapshot.version) {
      // Keep exactly one previous generation. The payload is written before
      // state.json commits, so a crash can leave velocity vN with state vN-1;
      // resume must then load the vN-1 momentum this generation preserves.
      await fsp.rm(path.join(this.dir, "velocity.prev.bin"), { force: true }).catch(() => undefined);
      await fsp.rm(path.join(this.dir, "velocity.prev.json"), { force: true }).catch(() => undefined);
      await fsp
        .rename(path.join(this.dir, "velocity.json"), path.join(this.dir, "velocity.prev.json"))
        .catch(() => undefined);
      await fsp
        .rename(path.join(this.dir, "velocity.bin"), path.join(this.dir, "velocity.prev.bin"))
        .catch(() => undefined);
    }
    await writeJson(path.join(this.dir, "velocity.json"), {
      format: snapshot.format,
      version: snapshot.version,
      numel: snapshot.numel,
      tensors: snapshot.tensors,
    });
    await writeFileAtomic(path.join(this.dir, "velocity.bin"), snapshot.payload);
  }

  async loadVelocity(spec: ModelSpec): Promise<Params | null> {
    const load = async (
      name: string,
    ): Promise<Params | null> => {
      const meta = await readJson<Omit<FloatSnapshot, "payload"> | undefined>(
        path.join(this.dir, `${name}.json`),
        undefined,
      );
      if (!meta || meta.version !== this.state.version) return null;
      const payload = await fsp.readFile(path.join(this.dir, `${name}.bin`)).catch(() => null);
      if (payload === null) return null;
      return deserializeFloat({ ...meta, format: "fp32", payload }, spec);
    };
    // The current momentum is right unless the write landed before the state
    // commit. Then the previous generation is the one the state names; never
    // pair old state with newer momentum, and never mix versions.
    return (await load("velocity")) ?? (await load("velocity.prev"));
  }

  reputationFile(): string {
    return path.join(this.dir, "reputation.json");
  }

  logFile(): string {
    return path.join(this.dir, "run.log");
  }

  checkpointsDir(): string {
    return path.join(this.dir, "checkpoints");
  }
}

export interface PeerState {
  runId: string;
  version: number;
  round: number;
  paramsHash: string;
  savedAt: number;
  tensors: Array<{ name: string; shape: Shape; offset: number; bytes: number }>;
  numel: number;
}

/** The peer's local copy of the parameters, for resume after a restart. */
export class PeerStore {
  readonly dir: string;
  readonly runId: string;

  constructor(dir: string, runId: string) {
    this.dir = dir;
    this.runId = runId;
  }

  static forRun(runId: string): PeerStore {
    return new PeerStore(path.join(peersDir(), runId), runId);
  }

  async save(params: Params, version: number, round: number, paramsHash: string): Promise<void> {
    const snapshot = serializeFloat(params, version);
    await ensureDir(this.dir);
    await writeJson(path.join(this.dir, "local.json"), {
      runId: this.runId,
      version,
      round,
      paramsHash,
      savedAt: nowMs(),
      numel: snapshot.numel,
      tensors: snapshot.tensors,
    } satisfies PeerState);
    await writeFileAtomic(path.join(this.dir, "local.bin"), snapshot.payload);
  }

  async load(spec: ModelSpec): Promise<{ params: Params; version: number; round: number; paramsHash: string } | null> {
    const meta = await readJson<PeerState | undefined>(path.join(this.dir, "local.json"), undefined);
    if (!meta || meta.runId !== this.runId) return null;
    const payload = await import("node:fs/promises").then((fsp) =>
      fsp.readFile(path.join(this.dir, "local.bin")).catch(() => null),
    );
    if (payload === null) return null;
    const params = deserializeFloat(
      { format: "fp32", version: meta.version, numel: meta.numel, tensors: meta.tensors, payload },
      spec,
    );
    return { params, version: meta.version, round: meta.round, paramsHash: meta.paramsHash };
  }
}
