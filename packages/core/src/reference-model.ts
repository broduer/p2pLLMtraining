/**
 * The reference language model: a small char-level MLP that trains on a CPU in
 * milliseconds, with a hand-written backward pass.
 *
 * This is the executable specification of the training loop. It is not a toy:
 * loss decreases, the swarm converges across three peers in the integration test,
 * and a peer that skips training is detected by spot-checks. It is also the
 * fallback trainer for machines without PyTorch, which is why it must be small
 * and boring rather than clever.
 *
 *   tokens[c] → emb[t] each (d)            → concat (C·d)
 *   h = relu(W1 · x + b1)                  → (H)
 *   logits = W2 · h + b2                   → (V)
 *   loss = cross-entropy(logits, target)
 */
import {
  type ModelSpec,
  type ParamTensor,
  type Params,
  type Shape,
  specOf,
  tensorSize,
} from "./params.ts";
import type { Batch } from "./dataset.ts";
import { Rng } from "./util.ts";

export interface ReferenceConfig {
  vocab: number;
  contextLength: number;
  hidden: number;
  embed: number;
}

export interface LossAndGrad {
  loss: number;
  grad: Params;
}

export const REFERENCE_ARCH = "mlp-char-lm";

/** Tensor layout, in canonical order. */
export function referenceSpec(config: ReferenceConfig): ModelSpec {
  const { vocab, contextLength, hidden, embed } = config;
  const input = contextLength * embed;
  const tensors: Array<{ name: string; shape: Shape }> = [
    { name: "emb", shape: [vocab, embed] },
    { name: "W1", shape: [hidden, input] },
    { name: "b1", shape: [hidden] },
    { name: "W2", shape: [vocab, hidden] },
    { name: "b2", shape: [vocab] },
  ];
  return {
    arch: REFERENCE_ARCH,
    tensors,
    numel: tensors.reduce((total, tensor) => total + tensorSize(tensor.shape), 0),
  };
}

/** Initialise the parameters with a deterministic, scaled normal-ish init. */
export function initReference(config: ReferenceConfig, seed: string): Params {
  const spec = referenceSpec(config);
  const rng = new Rng(seed);
  return spec.tensors.map((tensor) => {
    const size = tensorSize(tensor.shape);
    const data = new Float32Array(size);
    const fanIn = tensor.name === "W1" ? config.contextLength * config.embed : tensor.shape[1] ?? 1;
    const scale = Math.sqrt(2 / Math.max(1, fanIn)) * 0.6;
    for (let i = 0; i < size; i += 1) {
      // Box–Muller from the seeded generator: deterministic and portable.
      const u = Math.max(1e-9, rng.next());
      const v = rng.next();
      const normal = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
      data[i] = normal * scale;
    }
    return { name: tensor.name, shape: [...tensor.shape], data };
  });
}

export function referenceParams(config: ReferenceConfig, seed: string): Params {
  return initReference(config, seed);
}

function tensorOf(params: Params, name: string): ParamTensor {
  const found = params.find((tensor) => tensor.name === name);
  if (!found) throw new Error(`reference model is missing tensor ${name}`);
  return found;
}

function softmaxInPlace(logits: Float32Array): void {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i += 1) {
    const value = logits[i] as number;
    if (value > max) max = value;
  }
  let total = 0;
  for (let i = 0; i < logits.length; i += 1) {
    const value = Math.exp((logits[i] as number) - max);
    logits[i] = value;
    total += value;
  }
  const inv = total > 0 ? 1 / total : 0;
  for (let i = 0; i < logits.length; i += 1) logits[i] = (logits[i] as number) * inv;
}

/**
 * Loss and gradient for one batch, averaged over the batch. The backward pass is
 * written by hand so the whole trainer has no framework dependency.
 */
export function referenceLossAndGrad(
  params: Params,
  config: ReferenceConfig,
  batch: Batch,
): LossAndGrad {
  const { contextLength, embed, hidden, vocab } = config;
  const count = batch.inputs.length;
  if (count === 0) throw new Error("empty batch");

  const emb = tensorOf(params, "emb");
  const w1 = tensorOf(params, "W1");
  const b1 = tensorOf(params, "b1");
  const w2 = tensorOf(params, "W2");
  const b2 = tensorOf(params, "b2");

  const grad: Params = params.map((tensor) => ({
    name: tensor.name,
    shape: [...tensor.shape],
    data: new Float32Array(tensor.data.length),
  }));
  const gEmb = tensorOf(grad, "emb");
  const gW1 = tensorOf(grad, "W1");
  const gB1 = tensorOf(grad, "b1");
  const gW2 = tensorOf(grad, "W2");
  const gB2 = tensorOf(grad, "b2");

  const dim = contextLength * embed;
  const concat = new Float32Array(dim);
  const pre = new Float32Array(hidden);
  const act = new Float32Array(hidden);
  const logits = new Float32Array(vocab);
  const dLogits = new Float32Array(vocab);
  const dPre = new Float32Array(hidden);
  const dConcat = new Float32Array(dim);

  let lossSum = 0;

  for (let item = 0; item < count; item += 1) {
    const inputs = batch.inputs[item] as number[];
    const target = batch.targets[item] as number;
    if (inputs.length !== contextLength) throw new Error("batch window has the wrong length");
    if (target < 0 || target >= vocab) throw new Error(`target ${target} is outside the vocabulary`);

    /* forward: embeddings → concat */
    for (let c = 0; c < contextLength; c += 1) {
      const token = inputs[c] as number;
      if (token < 0 || token >= vocab) throw new Error(`token ${token} is outside the vocabulary`);
      const base = token * embed;
      concat.set(emb.data.subarray(base, base + embed), c * embed);
    }

    /* h = relu(W1·x + b1) */
    for (let h = 0; h < hidden; h += 1) {
      let sum = b1.data[h] as number;
      const row = h * dim;
      for (let i = 0; i < dim; i += 1) sum += (w1.data[row + i] as number) * (concat[i] as number);
      pre[h] = sum;
      act[h] = sum > 0 ? sum : 0;
    }

    /* logits = W2·h + b2 */
    for (let v = 0; v < vocab; v += 1) {
      let sum = b2.data[v] as number;
      const row = v * hidden;
      for (let h = 0; h < hidden; h += 1) sum += (w2.data[row + h] as number) * (act[h] as number);
      logits[v] = sum;
    }

    /* loss = cross-entropy(softmax(logits), target) */
    const targetLogit = logits[target] as number;
    let max = -Infinity;
    for (let v = 0; v < vocab; v += 1) {
      const value = logits[v] as number;
      if (value > max) max = value;
    }
    let sumExp = 0;
    for (let v = 0; v < vocab; v += 1) {
      const value = Math.exp((logits[v] as number) - max);
      logits[v] = value;
      sumExp += value;
    }
    lossSum += Math.log(sumExp) + max - targetLogit;

    /* dLogits = softmax − one-hot */
    for (let v = 0; v < vocab; v += 1) dLogits[v] = (logits[v] as number) / sumExp;
    dLogits[target] = (dLogits[target] as number) - 1;

    /* dW2 += dLogits ⊗ act, db2 += dLogits */
    for (let v = 0; v < vocab; v += 1) {
      const d = dLogits[v] as number;
      gB2.data[v] = (gB2.data[v] as number) + d;
      const row = v * hidden;
      for (let h = 0; h < hidden; h += 1) {
        gW2.data[row + h] = (gW2.data[row + h] as number) + d * (act[h] as number);
      }
    }

    /* dAct = W2ᵀ dLogits; dPre = dAct ⊙ relu'(pre) */
    dPre.fill(0);
    for (let h = 0; h < hidden; h += 1) {
      let sum = 0;
      for (let v = 0; v < vocab; v += 1) {
        sum += (w2.data[v * hidden + h] as number) * (dLogits[v] as number);
      }
      dPre[h] = pre[h] > 0 ? sum : 0;
    }

    /* dW1 += dPre ⊗ concat, db1 += dPre, dConcat = W1ᵀ dPre */
    dConcat.fill(0);
    for (let h = 0; h < hidden; h += 1) {
      const d = dPre[h] as number;
      gB1.data[h] = (gB1.data[h] as number) + d;
      const row = h * dim;
      for (let i = 0; i < dim; i += 1) {
        gW1.data[row + i] = (gW1.data[row + i] as number) + d * (concat[i] as number);
        dConcat[i] = (dConcat[i] as number) + (w1.data[row + i] as number) * d;
      }
    }

    /* dEmb rows for each context position */
    for (let c = 0; c < contextLength; c += 1) {
      const token = inputs[c] as number;
      const base = token * embed;
      for (let i = 0; i < embed; i += 1) {
        gEmb.data[base + i] = (gEmb.data[base + i] as number) + (dConcat[c * embed + i] as number);
      }
    }
  }

  /* average over the batch */
  const inv = 1 / count;
  for (const tensor of grad) {
    const data = tensor.data;
    for (let i = 0; i < data.length; i += 1) data[i] = (data[i] as number) * inv;
  }

  return { loss: lossSum / count, grad };
}

/** Loss only, for evaluation. */
export function referenceLoss(
  params: Params,
  config: ReferenceConfig,
  batch: Batch,
): number {
  return referenceLossAndGrad(params, config, batch).loss;
}

/** A model handle the trainer can drive generically. */
export interface TrainableModel {
  name: string;
  spec: ModelSpec;
  init(seed: string): Params;
  lossAndGrad(params: Params, batch: Batch): LossAndGrad;
  samplerOptions(): { contextLength: number; batchSize: number };
}

export function createReferenceModel(config: ReferenceConfig): TrainableModel {
  const spec = referenceSpec(config);
  return {
    name: REFERENCE_ARCH,
    spec,
    init: (seed) => initReference(config, seed),
    lossAndGrad: (params, batch) => referenceLossAndGrad(params, config, batch),
    samplerOptions: () => ({ contextLength: config.contextLength, batchSize: 8 }),
  };
}

/**
 * Invert a reference spec back to the config that produces it, so a peer can
 * adopt the model a run pinned instead of guessing its context length. Shapes
 * come from the spec itself: emb [vocab, embed], W1 [hidden, ctx*embed].
 */
export function referenceConfigOf(spec: ModelSpec): ReferenceConfig {
  const shapeOf = (name: string): Shape => spec.tensors.find((t) => t.name === name)?.shape ?? [];
  const emb = shapeOf("emb");
  const w1 = shapeOf("W1");
  const embed = Math.max(1, emb[1] ?? 1);
  const input = Math.max(embed * 2, w1[1] ?? embed * 8);
  return {
    vocab: Math.max(1, emb[0] ?? 1),
    embed,
    hidden: Math.max(1, w1[0] ?? 1),
    contextLength: Math.max(2, Math.floor(input / embed)),
  };
}

/** Convenience: the spec for a vocabulary size, used by the tests and the CLI. */
export function tinyReferenceConfig(vocab: number): ReferenceConfig {
  const contextLength = Math.min(8, Math.max(2, vocab - 1));
  return {
    vocab,
    contextLength,
    hidden: 32,
    embed: 8,
  };
}

export const specText = (config: ReferenceConfig): string =>
  specOf(referenceParams(config, "spec")).tensors.map((t) => `${t.name}:${t.shape.join("x")}`).join(", ");

export { softmaxInPlace };
