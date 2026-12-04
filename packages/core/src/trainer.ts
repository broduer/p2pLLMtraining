/**
 * The inner loop: H local optimizer steps, a pseudogradient, error feedback and
 * spot-check support. This file owns both the reference trainer and the math a
 * PyTorch worker must reproduce (see docs/PYTORCH.md).
 */
import {
  addInPlace,
  cloneParams,
  l2norm,
  pseudogradient,
  type ParamTensor,
  type Params,
  type RunConfig,
  zerosLike,
} from "./index-internal.ts";
import type { Batch, BatchSampler } from "./dataset.ts";
import type { TrainableModel } from "./reference-model.ts";
import { quantizeTensor, maxAbs } from "./params.ts";
import { sha256hex } from "./util.ts";

export interface RoundStats {
  loss: number;
  tokens: number;
  samples: number;
  steps: number;
  timeMs: number;
  checksum: string;
}

export interface InnerRoundResult {
  /** The local model after H steps. */
  local: Params;
  /** `start − local`, the pseudogradient the peer sends. */
  delta: Params;
  stats: RoundStats;
}

export interface TrainerState {
  t: number;
  m: Params;
  v: Params;
}

export interface TrainerOptions {
  model: TrainableModel;
  config: RunConfig;
}

/**
 * Inner trainer. Holds optimizer state across rounds (Adam moments or SGD
 * momentum). Peers are told the start parameters and the round seed, never the
 * optimizer state, so the state is local by construction.
 */
export class InnerTrainer {
  readonly model: TrainableModel;
  readonly config: RunConfig;
  #m: Params;
  #v: Params;
  #t = 0;

  constructor(options: TrainerOptions) {
    this.model = options.model;
    this.config = options.config;
    this.#m = this.config.innerOptimizer === "adamw" ? zerosLikeAll(this.model.spec) : [];
    this.#v = this.config.innerOptimizer === "adamw" ? zerosLikeAll(this.model.spec) : [];
  }

  get step(): number {
    return this.#t;
  }

  /** Snapshot the optimizer state so a spot-check can replay the round. */
  snapshotState(): TrainerState {
    return {
      t: this.#t,
      m: this.#m.map((tensor) => ({ ...tensor, data: new Float32Array(tensor.data) })),
      v: this.#v.map((tensor) => ({ ...tensor, data: new Float32Array(tensor.data) })),
    };
  }

  restoreState(state: TrainerState): void {
    this.#t = state.t;
    this.#m = state.m.map((tensor) => ({ ...tensor, data: new Float32Array(tensor.data) }));
    this.#v = state.v.map((tensor) => ({ ...tensor, data: new Float32Array(tensor.data) }));
  }

  /**
   * Replay a round from its start parameters and optimizer snapshot. Used by the
   * peer to answer a spot-check: if the peer trained honestly, the replayed
   * pseudogradient scores the same checksum it reported in its update.
   */
  replay(
    start: Params,
    sampler: BatchSampler,
    seed: string,
    round: number,
    peerIndex: number,
    state: TrainerState,
  ): InnerRoundResult {
    this.restoreState(state);
    return this.train(start, sampler, seed, round, peerIndex);
  }

  /** Train locally for one round, from the coordinator's parameters. */
  train(
    start: Params,
    sampler: BatchSampler,
    seed: string,
    round: number,
    peerIndex: number,
  ): InnerRoundResult {
    const began = Date.now();
    const params = cloneParams(start);
    const config = this.config;
    const steps = Math.max(1, Math.floor(config.innerSteps));
    const batches = sampler.batches(seed, round, peerIndex, steps);

    let lossSum = 0;
    let samples = 0;
    let tokens = 0;

    for (let step = 0; step < steps; step += 1) {
      const batch = batches[step] as Batch;
      const { loss, grad } = this.model.lossAndGrad(params, batch);
      lossSum += loss;
      samples += batch.inputs.length;
      tokens += batch.inputs.length * (batch.inputs[0]?.length ?? 0);

      // Global gradient-norm clipping keeps a single bad batch from moving the
      // local model far enough to be rejected by the coordinator.
      if (config.gradClip > 0) {
        const norm = l2norm(grad);
        if (norm > config.gradClip) {
          const scale = config.gradClip / norm;
          for (const tensor of grad) {
            const data = tensor.data;
            for (let i = 0; i < data.length; i += 1) data[i] = (data[i] as number) * scale;
          }
        }
      }

      const progress = steps <= 1 ? 1 : step / (steps - 1);
      const lr = config.lrInner * (1 - progress * (1 - config.innerDecay));
      this.#applyStep(params, grad, lr);
    }

    const delta = pseudogradient(start, params);
    const loss = lossSum / steps;

    return {
      local: params,
      delta,
      stats: {
        loss,
        tokens,
        samples,
        steps,
        timeMs: Date.now() - began,
        checksum: sha256hex(encodeFloats(delta)).slice(0, 32),
      },
    };
  }

  /** AdamW (decoupled weight decay) or SGD with momentum, in place. */
  #applyStep(params: Params, grad: Params, lr: number): void {
    const config = this.config;
    if (config.innerOptimizer === "sgd") {
      const velocity = this.#m;
      for (let t = 0; t < params.length; t += 1) {
        const p = (params[t] as ParamTensor).data;
        const g = (grad[t] as ParamTensor).data;
        const v = (velocity[t] as ParamTensor).data;
        for (let i = 0; i < p.length; i += 1) {
          const gv = (g[i] as number) + config.outerMomentum * (v[i] as number);
          v[i] = gv;
          p[i] = (p[i] as number) - lr * gv;
        }
      }
      return;
    }

    this.#t += 1;
    const t = this.#t;
    const b1 = config.beta1;
    const b2 = config.beta2;
    const eps = config.eps;
    const wd = config.weightDecay;
    const bias1 = 1 - Math.pow(b1, t);
    const bias2 = 1 - Math.pow(b2, t);

    for (let ti = 0; ti < params.length; ti += 1) {
      const p = (params[ti] as ParamTensor).data;
      const g = (grad[ti] as ParamTensor).data;
      const m = (this.#m[ti] as ParamTensor).data;
      const v = (this.#v[ti] as ParamTensor).data;
      for (let i = 0; i < p.length; i += 1) {
        const gradient = g[i] as number;
        m[i] = b1 * (m[i] as number) + (1 - b1) * gradient;
        v[i] = b2 * (v[i] as number) + (1 - b2) * gradient * gradient;
        const mHat = (m[i] as number) / bias1;
        const vHat = (v[i] as number) / bias2;
        const update = mHat / (Math.sqrt(vHat) + eps);
        p[i] = (p[i] as number) - lr * (update + wd * (p[i] as number));
      }
    }
  }
}

function zerosLikeAll(spec: { tensors: Array<{ name: string; shape: number[] }> }): Params {
  return spec.tensors.map((tensor) => ({
    name: tensor.name,
    shape: [...tensor.shape],
    data: new Float32Array(tensor.shape.reduce((total, dim) => total * dim, 1)),
  }));
}

/** Encode floats little-endian-ish for a stable checksum across peers. */
export function encodeFloats(params: Params): Buffer {
  const parts: Buffer[] = [];
  for (const tensor of params) {
    const buf = Buffer.alloc(tensor.data.length * 4);
    for (let i = 0; i < tensor.data.length; i += 1) buf.writeFloatLE(tensor.data[i] as number, i * 4);
    parts.push(buf);
  }
  return Buffer.concat(parts);
}

/**
 * The gradient a peer reports in a spot-check: the int8-quantized gradient of a
 * fixed batch. Two honest peers running the same code and data produce the same
 * checksum; a peer that skipped the round, used the wrong shard or lied does not.
 */
export function spotCheckGradient(
  model: TrainableModel,
  params: Params,
  batch: Batch,
): { checksum: string; norm: number; cosineReady: Params } {
  const { grad } = model.lossAndGrad(params, batch);
  const parts: Buffer[] = [];
  for (const tensor of grad) {
    const { q } = quantizeTensor(tensor.data);
    parts.push(Buffer.from(q.buffer, q.byteOffset, q.byteLength));
  }
  return {
    checksum: sha256hex(Buffer.concat(parts)),
    norm: l2norm(grad),
    cosineReady: grad,
  };
}

/** Apply an accepted outer delta to local parameters, in place. */
export function applyOuterDelta(params: Params, delta: Params): void {
  addInPlace(params, delta, 1);
}

/** Evaluation loss on a sampler's validation batches (not part of any update). */
export function evaluate(
  model: TrainableModel,
  params: Params,
  batches: Batch[],
): { loss: number; samples: number; tokens: number } {
  if (batches.length === 0) return { loss: 0, samples: 0, tokens: 0 };
  let loss = 0;
  let samples = 0;
  let tokens = 0;
  for (const batch of batches) {
    loss += model.lossAndGrad(params, batch).loss;
    samples += batch.inputs.length;
    tokens += batch.inputs.length * (batch.inputs[0]?.length ?? 0);
  }
  return { loss: loss / batches.length, samples, tokens };
}

/** Cap on a single coordinate, used by validation and by the tests. */
export function boundsOf(delta: Params): { maxAbs: number; norm: number } {
  let max = 0;
  for (const tensor of delta) {
    const value = maxAbs(tensor.data);
    if (value > max) max = value;
  }
  return { maxAbs: max, norm: l2norm(delta) };
}
