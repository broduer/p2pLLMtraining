/**
 * The persisted coordinator state for a run.
 *
 * Split from `store.ts` so the coordinator, the daemon and the CLI can share the
 * shape without importing the store's filesystem code.
 */
import type { RunConfig } from "./config.ts";
import type { ModelSpec } from "./params.ts";

export interface RunPeerRecord {
  index: number;
  nodeId: string;
  /** Raw Ed25519 public key, base64, pinned for the run. */
  ed: string;
  name: string;
  addr: string;
  state: "joining" | "active" | "stale" | "left" | "banned";
  shard: { start: number; end: number };
  joinedRound: number;
  lastSeen: number;
  samples: number;
  device: string;
}

export interface RunState {
  runId: string;
  createdAt: number;
  status: "running" | "paused" | "done" | "failed";
  arch: string;
  spec: ModelSpec;
  specHash: string;
  config: RunConfig;
  round: number;
  version: number;
  paramsHash: string;
  peers: RunPeerRecord[];
  nextIndex: number;
  port: number;
  evalLoss: number | null;
  bestLoss: number | null;
  lastError?: string;
}
