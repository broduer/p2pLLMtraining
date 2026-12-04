/**
 * Parameter containers, canonical int8 hashing, snapshots and deltas.
 *
 * The canonical form is int8 with a per-tensor scale: two nodes that hold the
 * same weights produce the same `paramsHash`, and a node that has drifted is
 * detected immediately instead of after a silently wrong round.
 */
import { sha256, sha256hex } from "./util.ts";

export type Shape = number[];

export interface ParamTensor {
  name: string;
  shape: Shape;
  data: Float32Array;
}

export type Params = ParamTensor[];

export interface TensorSpec {
  name: string;
  shape: Shape;
}

export interface ModelSpec {
  arch: string;
  tensors: TensorSpec[];
  numel: number;
}

export interface QuantizedTensor {
  name: string;
  shape: Shape;
  dtype: "int8";
  offset: number;
  bytes: number;
  scale: number;
}

export interface QuantizedParams {
  format: "int8";
  version: number;
  numel: number;
  tensors: QuantizedTensor[];
  payload: Buffer;
}

export class ParamsError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ParamsError";
  }
}

export const tensorSize = (shape: Shape): number =>
  shape.reduce((total, dim) => total * dim, 1);

export function numel(params: Params): number {
  let total = 0;
  for (const tensor of params) total += tensor.data.length;
  return total;
}

/** The largest parameter file the coordinator writes as `params.bin`. */
export const PARAMS_FILE_LIMIT = 64 * 1024 * 1024;

/** Whether these parameters fit in `params.bin`; larger models use checkpoints. */
export function paramsFitInFile(params: Params): boolean {
  return numel(params) * 4 <= PARAMS_FILE_LIMIT;
}

export function specOf(params: Params, arch = "custom"): ModelSpec {
  const tensors = params.map((tensor) => ({ name: tensor.name, shape: [...tensor.shape] }));
  return { arch, tensors, numel: params.reduce((total, t) => total + t.data.length, 0) };
}

export function specHash(spec: ModelSpec): string {
  const parts = [spec.arch];
  for (const tensor of spec.tensors) {
    parts.push(`${tensor.name}:${tensor.shape.join("x")}`);
  }
  return sha256hex(parts.join("|"));
}

export function specNumel(spec: ModelSpec): number {
  return spec.tensors.reduce((total, tensor) => total + tensorSize(tensor.shape), 0);
}

export function assertSameSpec(a: ModelSpec, b: ModelSpec): void {
  if (a.arch !== b.arch) throw new ParamsError(`model arch mismatch: ${a.arch} vs ${b.arch}`);
  if (a.tensors.length !== b.tensors.length) {
    throw new ParamsError(`tensor count mismatch: ${a.tensors.length} vs ${b.tensors.length}`);
  }
  for (let i = 0; i < a.tensors.length; i += 1) {
    const left = a.tensors[i] as TensorSpec;
    const right = b.tensors[i] as TensorSpec;
    if (left.name !== right.name) throw new ParamsError(`tensor ${i} name mismatch`);
    if (left.shape.join("x") !== right.shape.join("x")) {
      throw new ParamsError(`tensor ${left.name} shape mismatch`);
    }
  }
}

/** Validate a params container against a spec: shape and finiteness. */
export function assertParamsMatchSpec(params: Params, spec: ModelSpec): void {
  if (params.length !== spec.tensors.length) {
    throw new ParamsError(`expected ${spec.tensors.length} tensors, got ${params.length}`);
  }
  for (let i = 0; i < params.length; i += 1) {
    const tensor = params[i] as ParamTensor;
    const expected = spec.tensors[i] as TensorSpec;
    if (tensor.name !== expected.name) throw new ParamsError(`tensor ${i} is not ${expected.name}`);
    if (tensor.shape.join("x") !== expected.shape.join("x")) {
      throw new ParamsError(`tensor ${tensor.name} has shape ${tensor.shape.join("x")}, expected ${expected.shape.join("x")}`);
    }
    if (tensor.data.length !== tensorSize(expected.shape)) {
      throw new ParamsError(`tensor ${tensor.name} has ${tensor.data.length} values`);
    }
    for (let j = 0; j < tensor.data.length; j += 1) {
      if (!Number.isFinite(tensor.data[j] as number)) {
        throw new ParamsError(`tensor ${tensor.name} has a non-finite value at ${j}`);
      }
    }
  }
}

export function cloneParams(params: Params): Params {
  return params.map((tensor) => ({
    name: tensor.name,
    shape: [...tensor.shape],
    data: new Float32Array(tensor.data),
  }));
}

export function zerosLike(params: Params): Params {
  return params.map((tensor) => ({
    name: tensor.name,
    shape: [...tensor.shape],
    data: new Float32Array(tensor.data.length),
  }));
}

export function maxAbs(data: Float32Array): number {
  let max = 0;
  for (let i = 0; i < data.length; i += 1) {
    const value = Math.abs(data[i] as number);
    if (value > max) max = value;
  }
  return max;
}

export function l2norm(params: Params): number {
  let sum = 0;
  for (const tensor of params) {
    const data = tensor.data;
    for (let i = 0; i < data.length; i += 1) {
      const value = data[i] as number;
      sum += value * value;
    }
  }
  return Math.sqrt(sum);
}

export function dot(a: Params, b: Params): number {
  if (a.length !== b.length) throw new ParamsError("dot over different tensor counts");
  let sum = 0;
  for (let t = 0; t < a.length; t += 1) {
    const left = (a[t] as ParamTensor).data;
    const right = (b[t] as ParamTensor).data;
    const n = Math.min(left.length, right.length);
    for (let i = 0; i < n; i += 1) sum += (left[i] as number) * (right[i] as number);
  }
  return sum;
}

export function cosine(a: Params, b: Params): number {
  const denom = l2norm(a) * l2norm(b);
  if (denom <= 1e-30) return 0;
  return dot(a, b) / denom;
}

/** In-place `target += source * scale`. */
export function addInPlace(target: Params, source: Params, scale = 1): void {
  for (let t = 0; t < target.length; t += 1) {
    const dst = (target[t] as ParamTensor).data;
    const src = (source[t] as ParamTensor).data;
    const n = Math.min(dst.length, src.length);
    for (let i = 0; i < n; i += 1) dst[i] = (dst[i] as number) + (src[i] as number) * scale;
  }
}

/** `out = a + b * scale` without mutating either input. */
export function addScaled(a: Params, b: Params, scale: number): Params {
  const out = cloneParams(a);
  addInPlace(out, b, scale);
  return out;
}

/** The pseudogradient `start − local` (see docs/PROTOCOL.md §8). */
export function pseudogradient(start: Params, local: Params): Params {
  const out = cloneParams(start);
  addInPlace(out, local, -1);
  return out;
}

/** Sample-weighted mean of a list of params. */
export function weightedMean(items: Array<{ params: Params; weight: number }>): Params {
  const first = items[0];
  if (!first) throw new ParamsError("weightedMean of nothing");
  const out = zerosLike(first.params);
  let total = 0;
  for (const item of items) {
    total += item.weight;
    addInPlace(out, item.params, item.weight);
  }
  if (total <= 0) throw new ParamsError("weightedMean with no positive weight");
  const inv = 1 / total;
  for (const tensor of out) {
    const data = tensor.data;
    for (let i = 0; i < data.length; i += 1) data[i] = (data[i] as number) * inv;
  }
  return out;
}

/* ── canonical int8 quantization and hashing ───────────────────────── */

export function tensorScale(data: Float32Array): number {
  return Math.max(1e-12, maxAbs(data) / 127);
}

export function quantizeTensor(data: Float32Array): { q: Int8Array; scale: number } {
  const scale = tensorScale(data);
  const q = new Int8Array(data.length);
  for (let i = 0; i < data.length; i += 1) {
    const value = Math.round((data[i] as number) / scale);
    q[i] = value > 127 ? 127 : value < -127 ? -127 : value;
  }
  return { q, scale };
}

export function dequantizeTensor(q: Int8Array, scale: number): Float32Array {
  const data = new Float32Array(q.length);
  for (let i = 0; i < q.length; i += 1) data[i] = (q[i] as number) * scale;
  return data;
}

/**
 * Canonical params hash: the SHA-256 of each tensor's name, shape and int8
 * values, in canonical order. This is *the* consensus primitive.
 */
export function paramsHash(params: Params): string {
  const digest = sha256(`${params.length}`);
  const chunks: Buffer[] = [digest];
  for (const tensor of params) {
    const header = sha256(`${tensor.name}|${tensor.shape.join("x")}|${tensor.data.length}`);
    const { q } = quantizeTensor(tensor.data);
    chunks.push(header, Buffer.from(q.buffer, q.byteOffset, q.byteLength));
  }
  return sha256hex(Buffer.concat(chunks));
}

/** Serialize to the canonical int8 form used for snapshots and checkpoints. */
export function serializeQuantized(params: Params, version: number): QuantizedParams {
  const tensors: QuantizedTensor[] = [];
  const parts: Buffer[] = [];
  let offset = 0;
  for (const tensor of params) {
    const { q, scale } = quantizeTensor(tensor.data);
    tensors.push({
      name: tensor.name,
      shape: [...tensor.shape],
      dtype: "int8",
      offset,
      bytes: q.byteLength,
      scale,
    });
    parts.push(Buffer.from(q.buffer, q.byteOffset, q.byteLength));
    offset += q.byteLength;
  }
  return {
    format: "int8",
    version,
    numel: params.reduce((total, tensor) => total + tensor.data.length, 0),
    tensors,
    payload: Buffer.concat(parts),
  };
}

/** Inverse of `serializeQuantized`, validating every offset and shape. */
export function deserializeQuantized(snapshot: QuantizedParams, spec?: ModelSpec): Params {
  const total = snapshot.payload.length;
  let offset = 0;
  const params: Params = [];
  for (const tensor of snapshot.tensors) {
    if (tensor.offset !== offset) {
      throw new ParamsError(`tensor ${tensor.name} offset ${tensor.offset}, expected ${offset}`);
    }
    const expected = tensorSize(tensor.shape);
    if (tensor.bytes !== expected) {
      throw new ParamsError(`tensor ${tensor.name} has ${tensor.bytes} bytes, expected ${expected}`);
    }
    const end = offset + tensor.bytes;
    if (end > total) throw new ParamsError(`tensor ${tensor.name} runs past the payload`);
    const q = new Int8Array(snapshot.payload.subarray(offset, end));
    params.push({
      name: tensor.name,
      shape: [...tensor.shape],
      data: dequantizeTensor(q, tensor.scale),
    });
    offset = end;
  }
  if (offset !== total) throw new ParamsError(`payload has ${total - offset} unclaimed bytes`);
  if (spec) assertParamsMatchSpec(params, spec);
  return params;
}

export interface FloatSnapshot {
  format: "fp32";
  version: number;
  numel: number;
  tensors: Array<{ name: string; shape: Shape; offset: number; bytes: number }>;
  payload: Buffer;
}

/**
 * Lossless fp32 snapshot, used for joining peers and local checkpoints. Unlike
 * the int8 canonical form this is exact, so two nodes that apply the same steps
 * end up bit-identical instead of merely close.
 */
export function serializeFloat(params: Params, version: number): FloatSnapshot {
  const tensors: Array<{ name: string; shape: Shape; offset: number; bytes: number }> = [];
  const parts: Buffer[] = [];
  let offset = 0;
  for (const tensor of params) {
    const bytes = Buffer.from(tensor.data.buffer, tensor.data.byteOffset, tensor.data.byteLength);
    tensors.push({ name: tensor.name, shape: [...tensor.shape], offset, bytes: bytes.length });
    parts.push(bytes);
    offset += bytes.length;
  }
  return {
    format: "fp32",
    version,
    numel: numel(params),
    tensors,
    payload: Buffer.concat(parts),
  };
}

export function deserializeFloat(snapshot: FloatSnapshot, spec?: ModelSpec): Params {
  const total = snapshot.payload.length;
  let offset = 0;
  const params: Params = [];
  for (const tensor of snapshot.tensors) {
    if (tensor.offset !== offset) {
      throw new ParamsError(`tensor ${tensor.name} offset ${tensor.offset}, expected ${offset}`);
    }
    const expected = tensorSize(tensor.shape) * 4;
    if (tensor.bytes !== expected) {
      throw new ParamsError(`tensor ${tensor.name} has ${tensor.bytes} bytes, expected ${expected}`);
    }
    const end = offset + tensor.bytes;
    if (end > total) throw new ParamsError(`tensor ${tensor.name} runs past the payload`);
    const copy = Buffer.from(snapshot.payload.subarray(offset, end));
    params.push({
      name: tensor.name,
      shape: [...tensor.shape],
      data: new Float32Array(copy.buffer, copy.byteOffset, copy.byteLength / 4),
    });
    offset = end;
  }
  if (offset !== total) throw new ParamsError(`payload has ${total - offset} unclaimed bytes`);
  if (spec) assertParamsMatchSpec(params, spec);
  return params;
}

/** Human-readable summary for the dashboard. */
export function describeParams(params: Params): string {
  return `${params.length} tensors, ${numel(params)} parameters`;
}
