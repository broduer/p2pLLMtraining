/**
 * Top-k sparsification, int8 quantization and error feedback.
 *
 * The format is frozen in docs/PROTOCOL.md §6:
 *
 *   per tensor: u32 count ‖ u32[count] indices ‖ i8[count] values ‖ f32 scale
 *
 * Error feedback matters for correctness, not bandwidth: coordinates dropped this
 * round are accumulated and re-sent next round, so top-k is unbiased over time
 * instead of quietly forgetting most of the update.
 */
import {
  assertParamsMatchSpec,
  cloneParams,
  type Params,
  type ParamTensor,
  type Shape,
  ParamsError,
  zerosLike,
} from "./params.ts";
import { sha256hex } from "./util.ts";

export interface SparseTensor {
  indices: Uint32Array;
  values: Int8Array;
  scale: number;
}

export interface SparseDelta {
  tensors: SparseTensor[];
  numel: number;
  k: number;
}

export const SPARSE_FORMAT = "sparse-int8-topk-v1";

/** The k-th largest absolute value in a Float32Array, in O(n) average. */
function kthLargestAbs(values: Float32Array, k: number): number {
  const n = values.length;
  if (k <= 0) return Infinity;
  if (k >= n) return 0;

  const scratch = new Float32Array(n);
  for (let i = 0; i < n; i += 1) scratch[i] = Math.abs(values[i] as number);

  let left = 0;
  let right = n - 1;
  const target = n - k; // 0-based rank when ascending

  while (true) {
    if (left === right) return scratch[left] as number;
    const pivot = scratch[(left + right) >> 1] as number;
    let i = left;
    let j = right;
    while (i <= j) {
      while ((scratch[i] as number) < pivot) i += 1;
      while ((scratch[j] as number) > pivot) j -= 1;
      if (i <= j) {
        const tmp = scratch[i] as number;
        scratch[i] = scratch[j] as number;
        scratch[j] = tmp;
        i += 1;
        j -= 1;
      }
    }
    if (target <= j) right = j;
    else if (target >= i) left = i;
    else return scratch[target] as number;
  }
}

/** Select the top-k coordinates of one tensor, quantized to int8. */
export function sparsifyTensor(
  tensor: ParamTensor,
  fraction: number,
): SparseTensor {
  const data = tensor.data;
  const n = data.length;
  const clamped = fraction >= 1 ? 1 : fraction <= 0 ? 0 : fraction;
  const keep = Math.max(n === 0 ? 0 : 1, Math.min(n, Math.round(n * clamped)));

  if (keep >= n) {
    const indices = new Uint32Array(n);
    for (let i = 0; i < n; i += 1) indices[i] = i;
    // The wire carries the scale as f32: round it here too, so the sender's
    // reconstruction and the receiver's are bit-identical.
    const scale = Math.fround(Math.max(1e-12, maxAbsOf(data) / 127));
    const values = new Int8Array(n);
    for (let i = 0; i < n; i += 1) values[i] = quantizeOne(data[i] as number, scale);
    return { indices, values, scale };
  }

  const threshold = kthLargestAbs(data, keep);
  const selected: number[] = [];
  for (let i = 0; i < n; i += 1) {
    if (Math.abs(data[i] as number) > threshold) selected.push(i);
  }
  // Ties at the threshold: take them in canonical order until `keep` is reached.
  for (let i = 0; i < n && selected.length < keep; i += 1) {
    if (Math.abs(data[i] as number) === threshold) selected.push(i);
  }
  selected.sort((a, b) => a - b);
  const indices = Uint32Array.from(selected.slice(0, keep));

  let scaleRaw = 0;
  for (const index of indices) {
    const value = Math.abs(data[index] as number);
    if (value > scaleRaw) scaleRaw = value;
  }
  const scale = Math.fround(Math.max(1e-12, scaleRaw / 127));
  const values = new Int8Array(indices.length);
  for (let i = 0; i < indices.length; i += 1) {
    values[i] = quantizeOne(data[indices[i] as number] as number, scale);
  }
  return { indices, values, scale };
}

function quantizeOne(value: number, scale: number): number {
  const q = Math.round(value / scale);
  return q > 127 ? 127 : q < -127 ? -127 : q;
}

function maxAbsOf(data: Float32Array): number {
  let max = 0;
  for (let i = 0; i < data.length; i += 1) {
    const value = Math.abs(data[i] as number);
    if (value > max) max = value;
  }
  return max;
}

export interface SparsifyResult {
  delta: SparseDelta;
  /** The dense reconstruction of what was sent (zeros where dropped). */
  decoded: Params;
  bytes: number;
}

/** Sparsify every tensor of a delta. */
export function sparsify(params: Params, fraction: number): SparsifyResult {
  const tensors: SparseTensor[] = [];
  const decoded: Params = [];
  for (const tensor of params) {
    const sparse = sparsifyTensor(tensor, fraction);
    tensors.push(sparse);
    decoded.push({ name: tensor.name, shape: [...tensor.shape], data: densify(sparse, tensor.data.length) });
  }
  const numelTotal = params.reduce((total, tensor) => total + tensor.data.length, 0);
  const kTotal = tensors.reduce((total, tensor) => total + tensor.indices.length, 0);
  const delta: SparseDelta = { tensors, numel: numelTotal, k: kTotal };
  return { delta, decoded, bytes: encodeSparse(delta).length };
}

function densify(sparse: SparseTensor, size: number): Float32Array {
  const out = new Float32Array(size);
  for (let i = 0; i < sparse.indices.length; i += 1) {
    out[sparse.indices[i] as number] = (sparse.values[i] as number) * sparse.scale;
  }
  return out;
}

/**
 * Error feedback: add the leftover residual to the new delta, then keep what the
 * compression dropped. Call order per round:
 *   delta = pseudogradient(start, local)
 *   delta += residual
 *   { decoded } = sparsify(delta)
 *   residual = delta − decoded
 */
export function applyErrorFeedback(delta: Params, residual: Params | null): Params {
  const out = cloneParams(delta);
  if (residual) {
    for (let t = 0; t < out.length; t += 1) {
      const dst = (out[t] as ParamTensor).data;
      const src = (residual[t] as ParamTensor).data;
      const n = Math.min(dst.length, src.length);
      for (let i = 0; i < n; i += 1) dst[i] = (dst[i] as number) + (src[i] as number);
    }
  }
  return out;
}

export function updateResidual(delta: Params, decoded: Params): Params {
  const residual = zerosLike(delta);
  for (let t = 0; t < delta.length; t += 1) {
    const dst = (residual[t] as ParamTensor).data;
    const sent = (delta[t] as ParamTensor).data;
    const back = (decoded[t] as ParamTensor).data;
    const n = Math.min(dst.length, sent.length, back.length);
    for (let i = 0; i < n; i += 1) dst[i] = (sent[i] as number) - (back[i] as number);
  }
  return residual;
}

/** Pack a sparse delta into the frozen wire format. */
export function encodeSparse(delta: SparseDelta): Buffer {
  const parts: Buffer[] = [];
  for (const tensor of delta.tensors) {
    const count = tensor.indices.length;
    if (count > 0 && count < 1) throw new ParamsError("impossible sparse tensor");
    const head = Buffer.alloc(4);
    head.writeUInt32BE(count, 0);
    const indices = Buffer.alloc(count * 4);
    for (let i = 0; i < count; i += 1) indices.writeUInt32BE(tensor.indices[i] as number, i * 4);
    const values = Buffer.from(tensor.values.buffer, tensor.values.byteOffset, count);
    const scale = Buffer.alloc(4);
    scale.writeFloatBE(tensor.scale, 0);
    parts.push(head, indices, values, scale);
  }
  return Buffer.concat(parts);
}

/** Decode the frozen wire format. Rejects malformed, unsorted or out-of-range data. */
export function decodeSparse(
  payload: Uint8Array,
  spec: { tensors: Array<{ name: string; shape: Shape }> },
  numel: number,
): SparseDelta {
  const buf = Buffer.from(payload);
  let offset = 0;
  const tensors: SparseTensor[] = [];
  let totalK = 0;

  for (const expected of spec.tensors) {
    if (offset + 4 > buf.length) throw new ParamsError(`sparse payload ended before ${expected.name}`);
    const count = buf.readUInt32BE(offset);
    offset += 4;

    const size = expected.shape.reduce((total, dim) => total * dim, 1);
    if (count > size) throw new ParamsError(`tensor ${expected.name} declares ${count} of ${size} indices`);
    if (offset + count * 4 + count + 4 > buf.length) {
      throw new ParamsError(`sparse payload truncated in ${expected.name}`);
    }

    const indices = new Uint32Array(count);
    let previous = -1;
    for (let i = 0; i < count; i += 1) {
      const index = buf.readUInt32BE(offset);
      offset += 4;
      if (index >= size) throw new ParamsError(`tensor ${expected.name} index ${index} out of range`);
      if (index <= previous) throw new ParamsError(`tensor ${expected.name} indices are not increasing`);
      indices[i] = index;
      previous = index;
    }

    const values = new Int8Array(count);
    for (let i = 0; i < count; i += 1) {
      values[i] = buf.readInt8(offset);
      offset += 1;
    }

    const scale = Math.fround(buf.readFloatBE(offset));
    offset += 4;
    if (!Number.isFinite(scale) || scale < 0) {
      throw new ParamsError(`tensor ${expected.name} has an invalid scale`);
    }

    tensors.push({ indices, values, scale });
    totalK += count;
  }

  if (offset !== buf.length) throw new ParamsError(`sparse payload has ${buf.length - offset} extra bytes`);
  return { tensors, numel, k: totalK };
}

/** Dense params of a sparse delta, validated against a spec. */
export function denseOf(
  delta: SparseDelta,
  spec: { arch: string; tensors: Array<{ name: string; shape: Shape }>; numel: number },
): Params {
  if (delta.tensors.length !== spec.tensors.length) {
    throw new ParamsError(`sparse delta has ${delta.tensors.length} tensors, spec has ${spec.tensors.length}`);
  }
  const params: Params = spec.tensors.map((tensor, i) => {
    const sparse = delta.tensors[i] as SparseTensor;
    const size = tensor.shape.reduce((total, dim) => total * dim, 1);
    return { name: tensor.name, shape: [...tensor.shape], data: densify(sparse, size) };
  });
  assertParamsMatchSpec(params, spec);
  return params;
}

/** A cheap checksum of a sparse delta for verification messages. */
export function sparseChecksum(delta: SparseDelta): string {
  return sha256hex(encodeSparse(delta));
}
