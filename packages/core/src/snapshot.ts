/**
 * Snapshot transfer: one frame when the fp32 snapshot fits, otherwise chunks.
 *
 * A model above `params.bin`'s 64 MiB gate is still joined without raising
 * `MAX_FRAME`: the coordinator sends `params_snapshot_start` with the metadata
 * and then `params_snapshot_chunk` blobs, and the peer fills one buffer only
 * after every index, offset and length checks out. The bytes are the same fp32
 * snapshot either way, and the hash is verified before anything is adopted.
 */
import { MAX_FRAME, type JsonMessage } from "./protocol.ts";
import { type FloatSnapshot, tensorSize } from "./params.ts";

/** Each part stays well below `MAX_FRAME`, including its JSON header. */
export const SNAPSHOT_CHUNK = 8 * 1024 * 1024;
/** A peer refuses to assemble more than this, so a bad start cannot exhaust it. */
export const MAX_SNAPSHOT_BYTES = 2 * 1024 * 1024 * 1024;
/** Chunks below this would turn a large model into millions of frames. */
export const MIN_SNAPSHOT_CHUNK = 1024 * 1024;

export interface SnapshotChunk {
  header: JsonMessage;
  blob: Uint8Array;
}

export interface SnapshotPlan {
  /** The JSON `params_snapshot_start`; null when one blob frame carries it. */
  start: JsonMessage | null;
  chunks: SnapshotChunk[];
}

const headerOf = (snapshot: FloatSnapshot, hash: string): Omit<JsonMessage, "t"> => ({
  format: snapshot.format,
  version: snapshot.version,
  numel: snapshot.numel,
  tensors: snapshot.tensors,
  paramsHash: hash,
});

/** One frame if it fits, otherwise a start message and bounded chunks. */
export function planSnapshot(
  snapshot: FloatSnapshot,
  hash: string,
  chunkBytes?: number,
): SnapshotPlan {
  const payload = snapshot.payload;
  // The coordinator leaves the chunk size unset and gets one frame whenever it
  // fits; tests and other callers can ask for chunks explicitly.
  if (chunkBytes === undefined && payload.length <= MAX_FRAME - 4096) {
    return {
      start: null,
      chunks: [{ header: { t: "params_snapshot", ...headerOf(snapshot, hash) }, blob: payload }],
    };
  }

  const chunk = chunkBytes ?? SNAPSHOT_CHUNK;
  if (!Number.isSafeInteger(chunk) || chunk < 1) throw new Error("invalid snapshot chunk size");
  const chunks: SnapshotChunk[] = [];
  for (let offset = 0, index = 0; offset < payload.length; offset += chunk, index += 1) {
    const end = Math.min(offset + chunk, payload.length);
    chunks.push({
      header: { t: "params_snapshot_chunk", index, offset, bytes: end - offset },
      blob: payload.subarray(offset, end),
    });
  }
  return {
    start: {
      t: "params_snapshot_start",
      ...headerOf(snapshot, hash),
      bytes: payload.length,
      chunkBytes: chunk,
    },
    chunks,
  };
}

/**
 * Assemble one chunked snapshot. Every method throws on malformed input and
 * resets itself, so a peer answers one bad part with a fresh `resync` instead
 * of adopting a partial buffer or keeping stale parts across a rejoin.
 */
export class SnapshotAssembler {
  #parts: { header: JsonMessage; payload: Buffer; written: number; chunkBytes: number } | null = null;

  get active(): boolean {
    return this.#parts !== null;
  }

  reset(): void {
    this.#parts = null;
  }

  start(message: JsonMessage): void {
    this.#parts = null;
    if (message["format"] !== "fp32") throw new Error("snapshot is not fp32");
    const hash = String(message["paramsHash"] ?? "");
    if (!/^[0-9a-f]{64}$/.test(hash)) throw new Error("snapshot has no parameter hash");
    const tensors = message["tensors"];
    if (!Array.isArray(tensors) || tensors.length === 0) throw new Error("snapshot has no tensor list");

    let bytes = 0;
    let floats = 0;
    for (const tensor of tensors as Array<{ shape?: unknown }>) {
      const shape = Array.isArray(tensor.shape) ? (tensor.shape as number[]) : null;
      if (!shape || !shape.every((dim) => Number.isSafeInteger(dim) && dim >= 0 && dim <= 1_000_000)) {
        throw new Error("snapshot has an invalid tensor shape");
      }
      const size = tensorSize(shape);
      floats += size;
      bytes += size * 4;
      if (bytes > MAX_SNAPSHOT_BYTES) throw new Error("snapshot tensors exceed the snapshot ceiling");
    }

    const declaredBytes = Number(message["bytes"] ?? 0);
    const declaredFloats = Number(message["numel"] ?? -1);
    const chunkBytes = Number(message["chunkBytes"] ?? 0);
    if (
      !Number.isSafeInteger(declaredBytes) ||
      declaredBytes <= 0 ||
      declaredBytes > MAX_SNAPSHOT_BYTES ||
      declaredBytes !== bytes ||
      declaredFloats !== floats ||
      !Number.isSafeInteger(chunkBytes) ||
      chunkBytes < MIN_SNAPSHOT_CHUNK ||
      chunkBytes > MAX_FRAME - 4096
    ) {
      throw new Error("snapshot start does not match its tensors");
    }

    this.#parts = {
      header: message,
      payload: Buffer.alloc(declaredBytes),
      written: 0,
      chunkBytes,
    };
  }

  chunk(message: JsonMessage, blob: Uint8Array): { header: JsonMessage; payload: Buffer } | null {
    const parts = this.#parts;
    if (!parts) throw new Error("chunk outside a chunked snapshot");
    const index = Number(message["index"] ?? -1);
    const offset = Number(message["offset"] ?? -1);
    const declared = Number(message["bytes"] ?? -1);
    if (
      index !== Math.floor(parts.written / parts.chunkBytes) ||
      offset !== parts.written ||
      !Number.isSafeInteger(declared) ||
      declared < 1 ||
      declared !== blob.length ||
      parts.written + declared > parts.payload.length
    ) {
      throw new Error("snapshot chunk is out of place");
    }

    Buffer.from(blob).copy(parts.payload, parts.written);
    parts.written += declared;
    if (parts.written < parts.payload.length) return null;

    const done = { header: parts.header, payload: parts.payload };
    this.#parts = null;
    return done;
  }
}
