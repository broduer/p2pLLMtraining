/**
 * Per-run reputation: agreement EMA, strikes and bans.
 *
 * Reputation is deliberately unforgiving of *repeated* disagreement and
 * forgiving of a single bad round: an honest peer on a slow link or a slightly
 * different device should not be banned for one rejected update, and a peer that
 * systematically sends poison should be excluded after a few rounds.
 */
import { readJson, writeJson, clamp } from "./util.ts";

export interface ReputationEntry {
  /** Exponential moving average of agreement with the robust direction, [0,1]. */
  agreement: number;
  strikes: number;
  banned: boolean;
  accepted: number;
  rejected: number;
  rounds: number;
  lastReason?: string;
}

export interface ReputationFile {
  version: 1;
  peers: Record<string, ReputationEntry>;
}

export const BAN_STRIKES = 3;

const fresh = (): ReputationEntry => ({
  agreement: 0.5,
  strikes: 0,
  banned: false,
  accepted: 0,
  rejected: 0,
  rounds: 0,
});

export class ReputationBook {
  readonly file: string | null;
  peers: Record<string, ReputationEntry>;

  constructor(file: string | null = null, peers: Record<string, ReputationEntry> = {}) {
    this.file = file;
    this.peers = peers;
  }

  static async load(file: string): Promise<ReputationBook> {
    const data = await readJson<ReputationFile>(file, { version: 1, peers: {} });
    return new ReputationBook(file, data.peers ?? {});
  }

  async save(): Promise<void> {
    if (this.file === null) return;
    await writeJson(this.file, { version: 1, peers: this.peers } satisfies ReputationFile);
  }

  entry(peerIndex: number): ReputationEntry {
    const key = String(peerIndex);
    const existing = this.peers[key];
    if (existing) return existing;
    const created = fresh();
    this.peers[key] = created;
    return created;
  }

  /** The weight an update carries: 0 for a banned peer. */
  score(peerIndex: number): number {
    const entry = this.entry(peerIndex);
    return entry.banned ? 0 : clamp(entry.agreement, 0, 1);
  }

  isBanned(peerIndex: number): boolean {
    return this.entry(peerIndex).banned;
  }

  recordAccepted(peerIndex: number, cosineAgreement: number): void {
    const entry = this.entry(peerIndex);
    if (entry.banned) return;
    entry.rounds += 1;
    entry.accepted += 1;
    // A slow EMA: one bad round moves reputation, not too far.
    entry.agreement = clamp(0.7 * entry.agreement + 0.3 * clamp(cosineAgreement, 0, 1), 0, 1);
    entry.strikes = Math.max(0, entry.strikes - 1);
  }

  recordRejected(peerIndex: number, reason: string): void {
    const entry = this.entry(peerIndex);
    if (entry.banned) return;
    entry.rounds += 1;
    entry.rejected += 1;
    entry.agreement = clamp(entry.agreement * 0.8, 0, 1);
    entry.lastReason = reason;
  }

  /** Add a strike; returns whether this strike banned the peer. */
  strike(peerIndex: number, reason: string): boolean {
    const entry = this.entry(peerIndex);
    entry.strikes += 1;
    entry.lastReason = reason;
    entry.agreement = clamp(entry.agreement * 0.6, 0, 1);
    if (entry.strikes >= BAN_STRIKES) {
      entry.banned = true;
      return true;
    }
    return false;
  }

  /** A run-owner override, e.g. for a peer whose device is known-broken. */
  ban(peerIndex: number, reason: string): void {
    const entry = this.entry(peerIndex);
    entry.banned = true;
    entry.lastReason = reason;
  }

  snapshot(): Record<string, ReputationEntry> {
    return { ...this.peers };
  }
}
