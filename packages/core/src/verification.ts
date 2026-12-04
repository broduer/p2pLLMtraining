/**
 * Spot-check verification.
 *
 * With probability `spotCheckPct` per peer per round the coordinator asks a peer
 * to recompute a fixed batch and report a checksum of its gradient. Two honest
 * peers that run the same code on the same data produce the same checksum; a
 * peer that skipped the round, trained on the wrong shard or faked its loss does
 * not. Across devices (CUDA vs CPU, PyTorch vs reference) floating-point results
 * differ, so the fallback is a cosine similarity of the gradients.
 */
import { cosine, type Params } from "./index-internal.ts";
import { Rng, sha256hex } from "./util.ts";

export interface SpotCheckReport {
  /** SHA-256 of the int8-quantized gradient of the fixed batch. */
  checksum: string;
  norm: number;
  /** Optional gradient itself, only sent when the coordinator asks for it. */
  gradient?: Params;
}

export interface SpotCheckVerdict {
  ok: boolean;
  reason?: string;
}

/** The public challenge seed: binds round, peer and the run's seed. */
export function challengeSeed(runSeed: string, round: number, peerIndex: number): string {
  return sha256hex(`spotcheck|${runSeed}|${round}|${peerIndex}`).slice(0, 32);
}

/**
 * Whether to ask this peer for a spot-check this round. Deterministic given the
 * run seed, so a coordinator cannot selectively audit only dissenting peers and
 * a peer cannot predict the draw from its own state.
 */
export function shouldSpotCheck(
  runSeed: string,
  round: number,
  peerIndex: number,
  pct: number,
): boolean {
  if (pct <= 0) return false;
  if (pct >= 1) return true;
  const rng = new Rng(`audit|${runSeed}|${round}|${peerIndex}`);
  return rng.next() < pct;
}

/** Pick the peers to audit this round (at most `max`). */
export function pickAudits(
  runSeed: string,
  round: number,
  peerIndices: number[],
  pct: number,
  max = 3,
): number[] {
  const picked = peerIndices.filter((index) => shouldSpotCheck(runSeed, round, index, pct));
  return picked.slice(0, max);
}

/**
 * Compare a peer's spot-check with a reference report.
 *
 * - `exact`: same checksum. Correct for two peers on the reference trainer,
 *   where JavaScript arithmetic is deterministic.
 * - `gradient`: cosine similarity ≥ threshold, for mixed devices.
 */
export function compareSpotCheck(
  report: SpotCheckReport,
  reference: SpotCheckReport,
  threshold = 0.98,
): SpotCheckVerdict {
  if (report.checksum === reference.checksum) return { ok: true };

  if (report.gradient && reference.gradient) {
    const similarity = cosine(report.gradient, reference.gradient);
    if (similarity >= threshold) return { ok: true };
    return {
      ok: false,
      reason: `spot-check gradient cosine ${similarity.toFixed(4)} < ${threshold}`,
    };
  }

  const normRatio =
    reference.norm <= 1e-12 ? 1 : Math.abs(report.norm - reference.norm) / reference.norm;
  if (normRatio <= 1e-3) {
    return { ok: false, reason: "spot-check checksum differs at equal gradient norm" };
  }
  return { ok: false, reason: "spot-check does not match the reference gradient" };
}
