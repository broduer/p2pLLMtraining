/**
 * Robust aggregation of peer pseudogradients.
 *
 * A peer can send a huge step, a correctly-shaped but poisoned direction, or a
 * plausible update that is simply wrong. The coordinator rejects in that order:
 *
 *   1. shape/spec and finiteness       (cheap, catches malformed)
 *   2. cosine agreement with the robust
 *      median direction                (catches poisoning)
 *   3. norm z-score clamping           (catches a huge step)
 *   4. sample × reputation weighting   (credits work honestly)
 *   5. renormalisation                 (elastic membership, quorum)
 */
import {
  cosine,
  l2norm,
  type ModelSpec,
  type Params,
  type VerificationConfig,
  weightedMean,
} from "./index-internal.ts";
import { assertParamsMatchSpec } from "./params.ts";
import { median } from "./util.ts";

export interface CandidateUpdate {
  peerIndex: number;
  /** Dense pseudogradient, `start − local`. */
  delta: Params;
  samples: number;
  /** Reputation in [0, 1]; 0 excludes the update from the mean. */
  reputation: number;
}

export interface AggregateResult {
  mean: Params;
  accepted: number[];
  rejected: Array<{ peerIndex: number; reason: string }>;
  /** Cosine of each accepted update with the robust direction. */
  agreement: Map<number, number>;
  weight: number;
}

export interface AggregateOptions {
  spec: ModelSpec;
  config: VerificationConfig;
  /** Minimum number of accepted updates before the round is applied. */
  minAccepted?: number;
}

export function aggregate(
  updates: CandidateUpdate[],
  options: AggregateOptions,
): AggregateResult {
  const rejected: Array<{ peerIndex: number; reason: string }> = [];
  const candidates: CandidateUpdate[] = [];

  /* 1. shape and finiteness — never trust the size of a stranger's tensor */
  for (const update of updates) {
    try {
      assertParamsMatchSpec(update.delta, options.spec);
    } catch (error) {
      rejected.push({
        peerIndex: update.peerIndex,
        reason: `shape: ${(error as Error).message}`,
      });
      continue;
    }
    candidates.push(update);
  }

  if (candidates.length === 0) {
    return { mean: [], accepted: [], rejected, agreement: new Map(), weight: 0 };
  }

  /* 2. robust direction: the normalised sum of candidate directions */
  const unitSum = candidates[0] ? zeroLike(candidates[0].delta) : [];
  for (const candidate of candidates) {
    const norm = l2norm(candidate.delta);
    if (norm <= 1e-20) {
      rejected.push({ peerIndex: candidate.peerIndex, reason: "zero update" });
      continue;
    }
    addScaledInPlace(unitSum, candidate.delta, 1 / norm);
  }

  const surviving: CandidateUpdate[] = [];
  const agreement = new Map<number, number>();

  for (const candidate of candidates) {
    if (rejected.some((entry) => entry.peerIndex === candidate.peerIndex)) continue;
    const similarity = cosine(candidate.delta, unitSum);
    agreement.set(candidate.peerIndex, similarity);
    if (similarity < options.config.cosineThreshold) {
      rejected.push({
        peerIndex: candidate.peerIndex,
        reason: `cosine ${similarity.toFixed(3)} < ${options.config.cosineThreshold}`,
      });
      continue;
    }
    surviving.push(candidate);
  }

  if (surviving.length === 0) {
    return { mean: [], accepted: [], rejected, agreement, weight: 0 };
  }

  /* 3. norm z-score clamp against the robust median norm */
  const norms = surviving.map((candidate) => l2norm(candidate.delta));
  const medianNorm = median(norms);
  const deviations = norms.map((norm) => Math.abs(norm - medianNorm));
  const mad = Math.max(1e-12, median(deviations) * 1.4826);
  const clampZ = options.config.normZClamp;

  const accepted: CandidateUpdate[] = [];
  for (let i = 0; i < surviving.length; i += 1) {
    const candidate = surviving[i] as CandidateUpdate;
    const z = Math.abs((norms[i] as number) - medianNorm) / mad;
    if (z > clampZ) {
      rejected.push({
        peerIndex: candidate.peerIndex,
        reason: `norm z ${z.toFixed(2)} > ${clampZ}`,
      });
      continue;
    }
    accepted.push(candidate);
  }

  if (accepted.length === 0) {
    return { mean: [], accepted: [], rejected, agreement, weight: 0 };
  }

  const minAccepted = options.minAccepted ?? 1;
  if (accepted.length < minAccepted) {
    return {
      mean: [],
      accepted: accepted.map((candidate) => candidate.peerIndex),
      rejected,
      agreement,
      weight: 0,
    };
  }

  /* 4. the weighted mean: samples × reputation. Renormalisation is implicit. */
  const items = accepted.map((candidate) => ({
    params: candidate.delta,
    weight: Math.max(0, candidate.samples) * Math.max(0, Math.min(1, candidate.reputation)),
  }));
  const totalWeight = items.reduce((total, item) => total + item.weight, 0);
  if (totalWeight <= 0) {
    return {
      mean: [],
      accepted: accepted.map((candidate) => candidate.peerIndex),
      rejected,
      agreement,
      weight: 0,
    };
  }

  const mean = weightedMean(items);
  return {
    mean,
    accepted: accepted.map((candidate) => candidate.peerIndex),
    rejected,
    agreement,
    weight: totalWeight,
  };
}

/** The outer optimizer: Nesterov momentum on the aggregated pseudogradient. */
export class OuterOptimizer {
  #velocity: Params | null = null;
  #lr: number;
  #momentum: number;
  step = 0;

  constructor(lr: number, momentum: number) {
    this.#lr = lr;
    this.#momentum = momentum;
  }

  /**
   * `v ← μv + g`, step `= −η (g + μv)` with `g` the aggregated
   * pseudogradient (`start − local`), so a positive η moves toward the local
   * models. Returns the dense step without touching the parameters: the
   * coordinator quantizes it, then applies the *broadcast* form so peers can
   * reconstruct the identical result.
   */
  computeStep(gradient: Params): Params {
    if (this.#velocity === null || this.#velocity.length !== gradient.length) {
      this.#velocity = zeroLike(gradient);
    }
    const velocity = this.#velocity;
    const mu = this.#momentum;
    const step = zeroLike(gradient);

    for (let t = 0; t < gradient.length; t += 1) {
      const g = (gradient[t] as { data: Float32Array }).data;
      const v = (velocity[t] as { data: Float32Array }).data;
      const out = (step[t] as { data: Float32Array }).data;
      for (let i = 0; i < g.length; i += 1) {
        v[i] = mu * (v[i] as number) + (g[i] as number);
        out[i] = -this.#lr * ((g[i] as number) + mu * (v[i] as number));
      }
    }
    this.step += 1;
    return step;
  }

  /** `θ ← θ + step` in place, with a step peers can reproduce exactly. */
  applyStep(params: Params, step: Params): void {
    for (let t = 0; t < params.length; t += 1) {
      const p = (params[t] as { data: Float32Array }).data;
      const s = (step[t] as { data: Float32Array }).data;
      for (let i = 0; i < p.length && i < s.length; i += 1) {
        p[i] = (p[i] as number) + (s[i] as number);
      }
    }
  }

  /** Restore momentum from a checkpoint. */
  restore(velocity: Params): void {
    this.#velocity = velocity;
  }

  snapshot(): Params | null {
    return this.#velocity;
  }
}

function zeroLike(params: Params): Params {
  return params.map((tensor) => ({
    name: tensor.name,
    shape: [...tensor.shape],
    data: new Float32Array(tensor.data.length),
  }));
}

function addScaledInPlace(target: Params, source: Params, scale: number): void {
  for (let t = 0; t < target.length; t += 1) {
    const dst = (target[t] as { data: Float32Array }).data;
    const src = (source[t] as { data: Float32Array }).data;
    for (let i = 0; i < dst.length && i < src.length; i += 1) {
      dst[i] = (dst[i] as number) + (src[i] as number) * scale;
    }
  }
}
