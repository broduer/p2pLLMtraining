/**
 * Configuration: defaults, merging, validation and persistence.
 *
 * `~/.alphaai/config.json` is merged over the defaults, environment overrides are
 * merged over that, and a run's own manifest config is merged over that at join
 * time — so an operator can set machine-wide caps while a run still decides its
 * algorithm hyperparameters.
 */
import path from "node:path";
import {
  clamp,
  ensureDir,
  parseSize,
  readJson,
  alphaaiHome,
  writeJson,
  type LogLevel,
} from "./util.ts";

export interface VerificationConfig {
  /** Probability that a peer is asked for a spot-check recomputation per round. */
  spotCheckPct: number;
  /** Minimum cosine agreement with the robust median to be accepted. */
  cosineThreshold: number;
  /** Reject values above this multiple of the update's own max magnitude. */
  maxAbsMultiplier: number;
  /** Reject norms further than this many robust z-scores from the median. */
  normZClamp: number;
  /** Checkpoint shard replicas to keep across the swarm. */
  redundantShards: number;
  /** Optional proof-of-work admission difficulty in bits (0 = off). */
  powBits: number;
}

export interface RunConfig {
  /** Local optimizer steps per round. The whole point of DiLoCo. */
  innerSteps: number;
  /** Inner learning rate at the start of a round. */
  lrInner: number;
  /** Cosine decay factor applied inside the round (1 = constant). */
  innerDecay: number;
  /** Micro-batch size per inner step. */
  batchSize: number;
  /** Sequence length for language models (ignored by the reference model). */
  seqLen: number;
  /**
   * Reference-model dimensions when no PyTorch worker is configured. The
   * embedding width is the cheap way to make a run large enough that its
   * weights only fit in signed checkpoints, not `params.bin`.
   */
  reference: {
    /** Hidden width of the MLP. */
    hidden: number;
    /** Embedding width per token. */
    embed: number;
  };
  /** Inner optimizer. */
  innerOptimizer: "adamw" | "sgd";
  /** AdamW betas. */
  beta1: number;
  beta2: number;
  /** Adam epsilon. */
  eps: number;
  /** Weight decay for the inner optimizer. */
  weightDecay: number;
  /** Global gradient-norm clip for the inner loop (0 = off). */
  gradClip: number;
  /** Outer learning rate applied by the coordinator. */
  outerLr: number;
  /** Outer Nesterov momentum. */
  outerMomentum: number;
  /** Fraction of coordinates a peer sends per tensor (0 < k ≤ 1). */
  topK: number;
  /** Rounds a peer may miss before it must retrain from scratch (staleness). */
  staleness: number;
  /** Fraction of active peers that must contribute before an outer step. */
  quorumPct: number;
  /** Deadline for a round, in milliseconds. */
  roundTimeoutMs: number;
  /** Save a sharded checkpoint every N rounds (0 = never). */
  checkpointEvery: number;
  /** Evaluate on the held-out split every N rounds (0 = never). */
  evalEvery: number;
  /** Maximum bytes a single peer update may occupy. */
  maxUpdateBytes: number;
  /** Verification knobs. */
  verification: VerificationConfig;
}

export interface NodeConfig {
  /** Display name for this machine. */
  name: string;
  /** Address to bind listeners to. */
  bindHost: string;
  /** Coordinator port (`0` = any free port). */
  listenPort: number;
  /** Dashboard/API port on loopback (`0` = any free port). */
  uiPort: number;
  /** Maximum concurrent connections. */
  maxConns: number;
  /** Maximum concurrent connections from one remote address. */
  maxConnsPerIp: number;
  /** Handshake deadline. */
  handshakeTimeoutMs: number;
  /** Heartbeat interval for peers. */
  heartbeatIntervalMs: number;
  /** Bandwidth cap in kbit/s (0 = unlimited). */
  bandwidthKbps: number;
  /** Local Python worker command (empty = reference trainer only). */
  workerCommand: string;
  /** Restart the worker when it exits (with backoff). */
  restartWorker: boolean;
  /** Pause training when the machine is on battery. */
  pauseOnBattery: boolean;
  /** Only train when the user is idle. */
  onlyIdle: boolean;
  /** CPU threads a peer may use for the reference trainer (0 = auto). */
  cpuThreads: number;
  /** Memory ceiling for the reference trainer, MB (0 = unlimited). */
  maxMemoryMB: number;
  /** Log level. */
  logLevel: LogLevel;
  /** Optional seed node addresses for discovery (`host:port`). */
  seeds: string[];
  /** Request a proof-of-work for admission to open runs. */
  powBits: number;
}

export interface Config {
  node: NodeConfig;
  run: RunConfig;
}

export const DEFAULT_VERIFICATION: VerificationConfig = {
  spotCheckPct: 0.02,
  cosineThreshold: 0.2,
  maxAbsMultiplier: 4,
  normZClamp: 6,
  redundantShards: 2,
  powBits: 0,
};

export const DEFAULT_RUN: RunConfig = {
  innerSteps: 40,
  lrInner: 6e-4,
  innerDecay: 0.6,
  batchSize: 8,
  seqLen: 256,
  reference: { hidden: 32, embed: 8 },
  innerOptimizer: "adamw",
  beta1: 0.9,
  beta2: 0.95,
  eps: 1e-8,
  weightDecay: 0.01,
  gradClip: 1,
  outerLr: 0.7,
  outerMomentum: 0.9,
  topK: 0.02,
  staleness: 2,
  quorumPct: 0.5,
  roundTimeoutMs: 90_000,
  checkpointEvery: 10,
  evalEvery: 5,
  maxUpdateBytes: 64 * 1024 * 1024,
  verification: DEFAULT_VERIFICATION,
};

export const DEFAULT_NODE: NodeConfig = {
  name: "",
  bindHost: "0.0.0.0",
  listenPort: 7755,
  uiPort: 7756,
  maxConns: 128,
  maxConnsPerIp: 16,
  handshakeTimeoutMs: 10_000,
  heartbeatIntervalMs: 10_000,
  bandwidthKbps: 0,
  workerCommand: "",
  restartWorker: true,
  pauseOnBattery: true,
  onlyIdle: false,
  cpuThreads: 0,
  maxMemoryMB: 0,
  logLevel: "info",
  seeds: [],
  powBits: 0,
};

export const DEFAULT_CONFIG: Config = { node: DEFAULT_NODE, run: DEFAULT_RUN };

export function configFile(): string {
  return path.join(alphaaiHome(), "config.json");
}

/** Deep merge `over` onto `base` for plain objects; arrays and scalars replace. */
export function deepMerge<T>(base: T, over: unknown): T {
  if (over === undefined || over === null) return base;
  if (typeof base !== "object" || base === null || Array.isArray(base)) return over as T;
  if (typeof over !== "object" || Array.isArray(over)) return base;
  const out: Record<string, unknown> = { ...(base as unknown as Record<string, unknown>) };
  for (const [key, value] of Object.entries(over as Record<string, unknown>)) {
    const current = out[key];
    out[key] =
      current !== undefined && typeof current === "object" && current !== null && !Array.isArray(current)
        ? deepMerge(current, value)
        : value;
  }
  return out as T;
}

/** Merge a run's manifest config over the local defaults (and keep local caps). */
export function mergeRunConfig(local: RunConfig, remote: unknown): RunConfig {
  const merged = deepMerge(local, remote);
  merged.verification = { ...DEFAULT_VERIFICATION, ...(local.verification ?? {}) };
  return merged;
}

const legacyWarned = new Set<string>();

/**
 * A pre-rename `WEFT_<name>` variable. Every legacy name maps to its
 * `ALPHAAI_<name>` replacement and warns once per process, so the rename does
 * not silently drop a user's port, name, seeds, worker command or log level.
 */
function legacyEnv(env: NodeJS.ProcessEnv, name: string): string | undefined {
  const value = env[`WEFT_${name}`];
  if (value === undefined) return undefined;
  if (!legacyWarned.has(name)) {
    legacyWarned.add(name);
    process.emitWarning(
      `WEFT_${name} is the pre-rename name; rename it to ALPHAAI_${name}`,
      "AlphaAIRenameWarning",
    );
  }
  return value;
}

function envValue(env: NodeJS.ProcessEnv, name: string): string | undefined {
  const current = env[`ALPHAAI_${name}`];
  return current !== undefined ? current : legacyEnv(env, name);
}

/** Environment overrides; the pre-rename `WEFT_*` names still apply with a warning. */
export function applyEnv(cfg: Config, env: NodeJS.ProcessEnv = process.env): Config {
  const out = deepMerge(DEFAULT_CONFIG, cfg);
  const port = envValue(env, "PORT");
  if (port !== undefined && port.trim() !== "") out.node.listenPort = clamp(Number(port) || 0, 0, 65535);
  const uiPort = envValue(env, "UI_PORT");
  if (uiPort !== undefined && uiPort.trim() !== "") out.node.uiPort = clamp(Number(uiPort) || 0, 0, 65535);
  const seeds = envValue(env, "SEEDS");
  if (seeds !== undefined && seeds.trim() !== "") {
    out.node.seeds = seeds
      .split(",")
      .map((seed) => seed.trim())
      .filter(Boolean);
  }
  const name = envValue(env, "NAME");
  if (name !== undefined && name.trim() !== "") out.node.name = name.trim();
  const worker = envValue(env, "WORKER");
  if (worker !== undefined) out.node.workerCommand = worker.trim();
  const log = envValue(env, "LOG");
  if (log === "debug" || log === "info" || log === "warn" || log === "error") {
    out.node.logLevel = log;
  }
  return out;
}

/** Validate and normalise; returns a list of human-readable errors. */
export function validateConfig(cfg: Config): string[] {
  const errors: string[] = [];
  const { node, run } = cfg;

  const finite = (name: string, value: number, min: number, max: number): void => {
    if (!Number.isFinite(value)) errors.push(`${name} must be finite`);
    else if (value < min || value > max) errors.push(`${name} must be between ${min} and ${max}`);
  };

  finite("run.innerSteps", run.innerSteps, 1, 100_000);
  finite("run.batchSize", run.batchSize, 1, 4096);
  finite("run.seqLen", run.seqLen, 1, 1_000_000);
  finite("run.reference.hidden", run.reference?.hidden ?? DEFAULT_RUN.reference.hidden, 1, 4096);
  finite("run.reference.embed", run.reference?.embed ?? DEFAULT_RUN.reference.embed, 1, 1_000_000);
  finite("run.lrInner", run.lrInner, 0, 10);
  finite("run.innerDecay", run.innerDecay, 0, 1);
  finite("run.outerLr", run.outerLr, 0, 10);
  finite("run.outerMomentum", run.outerMomentum, 0, 1);
  finite("run.topK", run.topK, 1e-6, 1);
  finite("run.staleness", run.staleness, 0, 100);
  finite("run.quorumPct", run.quorumPct, 0.01, 1);
  finite("run.roundTimeoutMs", run.roundTimeoutMs, 1_000, 24 * 3600 * 1000);
  finite("run.maxUpdateBytes", run.maxUpdateBytes, 1024, 2 ** 32);
  finite("run.verification.cosineThreshold", run.verification.cosineThreshold, -1, 1);
  finite("run.verification.normZClamp", run.verification.normZClamp, 0.5, 100);
  finite("run.verification.spotCheckPct", run.verification.spotCheckPct, 0, 1);
  finite("run.verification.redundantShards", run.verification.redundantShards, 0, 64);
  finite("run.verification.powBits", run.verification.powBits, 0, 32);

  finite("node.listenPort", node.listenPort, 0, 65535);
  finite("node.uiPort", node.uiPort, 0, 65535);
  finite("node.maxConns", node.maxConns, 1, 100_000);
  finite("node.maxConnsPerIp", node.maxConnsPerIp, 1, 10_000);
  finite("node.bandwidthKbps", node.bandwidthKbps, 0, 1e9);
  finite("node.cpuThreads", node.cpuThreads, 0, 1024);

  if (node.listenPort !== 0 && node.listenPort === node.uiPort) {
    errors.push("node.listenPort and node.uiPort must differ");
  }
  if (!["debug", "info", "warn", "error"].includes(node.logLevel)) {
    errors.push("node.logLevel must be debug, info, warn or error");
  }
  return errors;
}

/** Load the config file, merge defaults and environment, and validate. */
export async function loadConfig(file: string = configFile()): Promise<Config> {
  const onDisk = await readJson<Partial<Config>>(file, {});
  const merged = applyEnv(deepMerge(DEFAULT_CONFIG, onDisk));
  const errors = validateConfig(merged);
  if (errors.length > 0) {
    throw new Error(`invalid config in ${file}:\n  ${errors.join("\n  ")}`);
  }
  return merged;
}

/** Load without ever throwing: a broken config falls back to defaults. */
export async function loadConfigSafe(file: string = configFile()): Promise<Config> {
  try {
    return await loadConfig(file);
  } catch {
    return applyEnv(DEFAULT_CONFIG);
  }
}

export async function saveConfig(cfg: Config, file: string = configFile()): Promise<void> {
  const errors = validateConfig(cfg);
  if (errors.length > 0) throw new Error(`refusing to save invalid config:\n  ${errors.join("\n  ")}`);
  await ensureDir(path.dirname(file));
  await writeJson(file, cfg);
}

/** Parse `--bandwidth 8Mbit`, `--bandwidth 512K`, or a bare kbit/s number. */
export function parseBandwidth(text: string): number {
  const match = /^\s*([0-9]*\.?[0-9]+)\s*(bit|kbit|mbit|gbit|kb|mb|gb|kbps|mbps)?\s*\/?s?\s*$/i.exec(text);
  if (!match) throw new Error(`invalid bandwidth: ${text}`);
  const value = Number(match[1]);
  const unit = (match[2] ?? "kbit").toLowerCase();
  if (unit.startsWith("g")) return Math.round(value * 1024 * 1024);
  if (unit.startsWith("m")) return Math.round(value * 1024);
  if (unit === "bit") return Math.round(value / 1000);
  return Math.round(value);
}

/** Parse `--max-memory 8GB` into MB. */
export function parseMemoryMB(text: string): number {
  return Math.round(parseSize(text) / (1024 * 1024));
}
