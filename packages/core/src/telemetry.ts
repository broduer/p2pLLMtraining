/**
 * Telemetry: round history, per-peer contribution ledger, and an event bus that
 * feeds the dashboard's live SSE stream.
 *
 * This is deliberately an in-memory, per-run structure with an explicit
 * snapshot: the daemon persists the parts it needs, and the dashboard reads the
 * snapshot. Nothing here is uploaded anywhere.
 */
import type { RunConfig } from "./config.ts";
import type { ModelSpec } from "./params.ts";
import { nowMs } from "./util.ts";

export interface RoundSummary {
  round: number;
  version: number;
  startedAt: number;
  endedAt: number;
  accepted: number[];
  rejected: Array<{ index: number; reason: string }>;
  loss: number | null;
  evalLoss: number | null;
  paramsHash: string;
  quorum: boolean;
  updateBytes: number;
  broadcastBytes: number;
  durationMs: number;
  checkpoint: boolean;
}

export interface PeerSummary {
  index: number;
  nodeId: string;
  name: string;
  addr: string;
  state: "joining" | "active" | "stale" | "left" | "banned";
  shard: { start: number; end: number };
  joinedRound: number;
  samples: number;
  tokens: number;
  rounds: number;
  accepted: number;
  rejected: number;
  strikes: number;
  banned: boolean;
  reputation: number;
  bytesIn: number;
  bytesOut: number;
  lastSeen: number;
  lastLoss: number | null;
  device: string;
  lastReject?: string;
}

export interface LedgerEntry {
  index: number;
  nodeId: string;
  name: string;
  tokens: number;
  samples: number;
  rounds: number;
  accepted: number;
  rejected: number;
  bytesIn: number;
  bytesOut: number;
  banned: boolean;
}

export interface TelemetryEvent {
  type:
    | "status"
    | "peer"
    | "round"
    | "ledger"
    | "checkpoint"
    | "eval"
    | "log"
    | "error";
  at: number;
  data: Record<string, unknown>;
}

export interface TelemetrySnapshot {
  runId: string;
  nodeName: string;
  role: "coordinator" | "peer";
  startedAt: number;
  round: number;
  version: number;
  paramsHash: string;
  arch: string;
  specHash: string;
  status: string;
  loss: number | null;
  evalLoss: number | null;
  config: RunConfig | null;
  spec: ModelSpec | null;
  peers: PeerSummary[];
  rounds: RoundSummary[];
  ledger: LedgerEntry[];
  bytesIn: number;
  bytesOut: number;
}

export class Telemetry {
  readonly runId: string;
  nodeName: string;
  readonly role: "coordinator" | "peer";
  readonly startedAt = nowMs();

  round = 0;
  version = 0;
  paramsHash = "";
  arch = "";
  specHash = "";
  status = "starting";
  loss: number | null = null;
  evalLoss: number | null = null;
  config: RunConfig | null = null;
  spec: ModelSpec | null = null;

  rounds: RoundSummary[] = [];
  peers = new Map<number, PeerSummary>();
  bytesIn = 0;
  bytesOut = 0;

  #subscribers = new Set<(event: TelemetryEvent) => void>();

  constructor(runId: string, nodeName: string, role: "coordinator" | "peer") {
    this.runId = runId;
    this.nodeName = nodeName;
    this.role = role;
  }

  peer(index: number, seed: Partial<PeerSummary> = {}): PeerSummary {
    const existing = this.peers.get(index);
    if (existing) return existing;
    const created: PeerSummary = {
      index,
      nodeId: "",
      name: `peer-${index}`,
      addr: "",
      state: "joining",
      shard: { start: 0, end: 0 },
      joinedRound: this.round,
      samples: 0,
      tokens: 0,
      rounds: 0,
      accepted: 0,
      rejected: 0,
      strikes: 0,
      banned: false,
      reputation: 0.5,
      bytesIn: 0,
      bytesOut: 0,
      lastSeen: nowMs(),
      lastLoss: null,
      device: "",
      ...seed,
    };
    this.peers.set(index, created);
    return created;
  }

  addRound(summary: RoundSummary): void {
    this.rounds.push(summary);
    if (this.rounds.length > 500) this.rounds.splice(0, this.rounds.length - 500);
    this.round = summary.round;
    this.version = summary.version;
    this.paramsHash = summary.paramsHash;
    this.loss = summary.loss;
    this.emit("round", { round: summary.round, version: summary.version, loss: summary.loss, accepted: summary.accepted.length });
  }

  emit(type: TelemetryEvent["type"], data: Record<string, unknown>): void {
    const event: TelemetryEvent = { type, at: nowMs(), data };
    for (const subscriber of this.#subscribers) {
      try {
        subscriber(event);
      } catch {
        /* a broken dashboard must never break training */
      }
    }
  }

  subscribe(subscriber: (event: TelemetryEvent) => void): () => void {
    this.#subscribers.add(subscriber);
    return () => this.#subscribers.delete(subscriber);
  }

  get subscriberCount(): number {
    return this.#subscribers.size;
  }

  ledger(): LedgerEntry[] {
    return [...this.peers.values()]
      .map((peer) => ({
        index: peer.index,
        nodeId: peer.nodeId,
        name: peer.name,
        tokens: peer.tokens,
        samples: peer.samples,
        rounds: peer.rounds,
        accepted: peer.accepted,
        rejected: peer.rejected,
        bytesIn: peer.bytesIn,
        bytesOut: peer.bytesOut,
        banned: peer.banned,
      }))
      .sort((a, b) => b.tokens - a.tokens);
  }

  snapshot(): TelemetrySnapshot {
    return {
      runId: this.runId,
      nodeName: this.nodeName,
      role: this.role,
      startedAt: this.startedAt,
      round: this.round,
      version: this.version,
      paramsHash: this.paramsHash,
      arch: this.arch,
      specHash: this.specHash,
      status: this.status,
      loss: this.loss,
      evalLoss: this.evalLoss,
      config: this.config,
      spec: this.spec,
      peers: [...this.peers.values()].sort((a, b) => a.index - b.index),
      rounds: this.rounds.slice(-60),
      ledger: this.ledger(),
      bytesIn: this.bytesIn,
      bytesOut: this.bytesOut,
    };
  }
}
