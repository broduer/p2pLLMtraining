/**
 * Sharded, content-addressed, signed checkpoints.
 *
 * A checkpoint is a lossless fp32 parameter payload split into shards, each
 * addressed by its SHA-256, with a manifest that lists the shards and their
 * holders and is signed by the coordinator. Resume verifies every shard against
 * its hash before a single byte is loaded, so a peer cannot substitute a
 * differently-trained model for a checkpoint.
 */
import fsp from "node:fs/promises";
import path from "node:path";
import {
  deserializeFloat,
  type FloatSnapshot,
  paramsHash,
  serializeFloat,
  type ModelSpec,
  type Params,
} from "./params.ts";
import type { Identity } from "./crypto.ts";
import { verifySignature } from "./crypto.ts";
import { b64, ensureDir, readJson, sha256, sha256hex, unb64, writeJson, nowMs } from "./util.ts";

export const CHECKPOINT_FORMAT = "alphaai-checkpoint-v1";
/** The pre-rename format: still read, never written. */
export const LEGACY_CHECKPOINT_FORMAT = "weft-checkpoint-v1";
export const DEFAULT_SHARD_BYTES = 8 * 1024 * 1024;

export interface CheckpointShard {
  /** SHA-256 of the shard bytes. */
  hash: string;
  size: number;
  /** Byte offset within the assembled payload. */
  offset: number;
  /** Peer node ids that hold a copy (may be empty for a coordinator-only copy). */
  holders: string[];
}

export interface CheckpointManifestBody {
  format: typeof CHECKPOINT_FORMAT;
  runId: string;
  version: number;
  createdAt: number;
  numel: number;
  specHash: string;
  /** Canonical int8 parameter hash of the saved weights. */
  paramsHash: string;
  tensors: FloatSnapshot["tensors"];
  shards: CheckpointShard[];
  bytes: number;
}

export interface CheckpointManifest extends CheckpointManifestBody {
  /** Base64 Ed25519 signature over the body's canonical JSON. */
  signature: string;
  /** Raw base64 Ed25519 public key of the signer. */
  ed: string;
}

function manifestBytes(body: CheckpointManifestBody): Buffer {
  return Buffer.from(JSON.stringify(body), "utf8");
}

export function signManifest(body: CheckpointManifestBody, identity: Identity): CheckpointManifest {
  const signature = b64(identity.sign(manifestBytes(body)));
  return {
    ...body,
    signature,
    ed: b64(identity.rawEdPub),
  };
}

export function verifyManifest(manifest: CheckpointManifest): boolean {
  const { signature, ed, ...body } = manifest;
  try {
    return verifySignature(unb64(ed), manifestBytes(body), unb64(signature));
  } catch {
    return false;
  }
}

export interface CheckpointInput {
  runId: string;
  version: number;
  params: Params;
  spec: ModelSpec;
  specHash: string;
  identity: Identity;
  shardBytes?: number;
  holders?: string[];
}

export interface SaveResult {
  manifest: CheckpointManifest;
  files: string[];
}

export class CheckpointStore {
  readonly dir: string;

  constructor(dir: string) {
    this.dir = path.resolve(dir);
  }

  versionDir(runId: string, version: number): string {
    return path.join(this.dir, runId, `v${String(version).padStart(8, "0")}`);
  }

  async save(input: CheckpointInput): Promise<SaveResult> {
    const shardBytes = Math.max(1024, input.shardBytes ?? DEFAULT_SHARD_BYTES);
    const dir = this.versionDir(input.runId, input.version);
    await ensureDir(dir);

    const snapshot = serializeFloat(input.params, input.version);
    const shards: CheckpointShard[] = [];
    const files: string[] = [];

    for (let offset = 0; offset < snapshot.payload.length; offset += shardBytes) {
      const end = Math.min(offset + shardBytes, snapshot.payload.length);
      const bytes = snapshot.payload.subarray(offset, end);
      const hash = sha256hex(bytes);
      const file = path.join(dir, `${hash}.shard`);
      await fsp.writeFile(file, bytes, { mode: 0o600 });
      shards.push({
        hash,
        size: bytes.length,
        offset,
        holders: [...(input.holders ?? [])],
      });
      files.push(file);
    }

    const body: CheckpointManifestBody = {
      format: CHECKPOINT_FORMAT,
      runId: input.runId,
      version: input.version,
      createdAt: nowMs(),
      numel: snapshot.numel,
      specHash: input.specHash,
      paramsHash: paramsHash(input.params),
      tensors: snapshot.tensors,
      shards,
      bytes: snapshot.payload.length,
    };

    const manifest = signManifest(body, input.identity);
    await writeJson(path.join(dir, "manifest.json"), manifest, 0o600);
    files.push(path.join(dir, "manifest.json"));

    return { manifest, files };
  }

  /** Load and verify a checkpoint. Every shard must match its hash. */
  async load(runId: string, version: number, spec?: ModelSpec): Promise<{ manifest: CheckpointManifest; params: Params }> {
    const dir = this.versionDir(runId, version);
    const manifest = await readJson<CheckpointManifest | undefined>(
      path.join(dir, "manifest.json"),
      undefined,
    );
    if (!manifest) throw new Error(`no checkpoint manifest for run ${runId} v${version}`);
    if (manifest.format !== CHECKPOINT_FORMAT && manifest.format !== LEGACY_CHECKPOINT_FORMAT) {
      throw new Error(`unknown checkpoint format ${manifest.format}`);
    }
    if (!verifyManifest(manifest)) throw new Error("checkpoint manifest signature is invalid");

    const parts: Buffer[] = [];
    let offset = 0;
    for (const shard of manifest.shards) {
      if (shard.offset !== offset) throw new Error(`checkpoint shard ${shard.hash} has a gap`);
      const file = path.join(dir, `${shard.hash}.shard`);
      let bytes: Buffer;
      try {
        bytes = await fsp.readFile(file);
      } catch {
        throw new Error(`checkpoint shard ${shard.hash} is missing`);
      }
      if (sha256hex(bytes) !== shard.hash) {
        throw new Error(`checkpoint shard ${shard.hash} does not match its hash`);
      }
      if (bytes.length !== shard.size) {
        throw new Error(`checkpoint shard ${shard.hash} has ${bytes.length} bytes, expected ${shard.size}`);
      }
      parts.push(bytes);
      offset += bytes.length;
    }

    const snapshot: FloatSnapshot = {
      format: "fp32",
      version: manifest.version,
      numel: manifest.numel,
      tensors: manifest.tensors,
      payload: Buffer.concat(parts),
    };
    const params = deserializeFloat(snapshot, spec);

    if (paramsHash(params) !== manifest.paramsHash) {
      throw new Error("checkpoint weights do not match the manifest's parameter hash");
    }

    return { manifest, params };
  }

  async list(runId: string): Promise<number[]> {
    let names: string[];
    try {
      names = await fsp.readdir(path.join(this.dir, runId));
    } catch {
      return [];
    }
    return names
      .map((name) => /^v(\d{8})$/.exec(name))
      .filter((match): match is RegExpExecArray => match !== null)
      .map((match) => Number(match[1]))
      .sort((a, b) => a - b);
  }

  async latestVersion(runId: string): Promise<number | null> {
    const versions = await this.list(runId);
    return versions.length === 0 ? null : (versions[versions.length - 1] as number);
  }

  /** Read one shard by hash for a peer that hosts it. */
  async readShard(runId: string, version: number, hash: string): Promise<Buffer | null> {
    try {
      const bytes = await fsp.readFile(path.join(this.versionDir(runId, version), `${hash}.shard`));
      return sha256hex(bytes) === hash ? bytes : null;
    } catch {
      return null;
    }
  }

  /** Record that a peer holds a shard (used for the manifest's holders list). */
  async addHolder(runId: string, version: number, hash: string, nodeId: string): Promise<void> {
    const dir = this.versionDir(runId, version);
    const file = path.join(dir, "manifest.json");
    const manifest = await readJson<CheckpointManifest | undefined>(file, undefined);
    if (!manifest) return;
    const shard = manifest.shards.find((entry) => entry.hash === hash);
    if (!shard) return;
    if (!shard.holders.includes(nodeId)) {
      shard.holders.push(nodeId);
      // The signature covers the body, so re-signing is the caller's job: this
      // only reports a holder update for a locally-owned manifest.
      await writeJson(file, manifest, 0o600);
    }
  }
}

/**
 * Assemble a checkpoint from shard bytes obtained elsewhere (a peer), verifying
 * every hash and the manifest's parameter hash before returning the weights.
 */
export function assembleFromShards(
  manifest: CheckpointManifest,
  shards: Map<string, Buffer>,
  spec?: ModelSpec,
): Params {
  if (!verifyManifest(manifest)) throw new Error("checkpoint manifest signature is invalid");
  const parts: Buffer[] = [];
  let offset = 0;
  for (const shard of manifest.shards) {
    if (shard.offset !== offset) throw new Error(`checkpoint shard ${shard.hash} has a gap`);
    const bytes = shards.get(shard.hash);
    if (!bytes) throw new Error(`checkpoint shard ${shard.hash} is unavailable`);
    if (bytes.length !== shard.size) throw new Error(`checkpoint shard ${shard.hash} is truncated`);
    if (sha256hex(bytes) !== shard.hash) throw new Error(`checkpoint shard ${shard.hash} is corrupt`);
    parts.push(bytes);
    offset += bytes.length;
  }
  const params = deserializeFloat(
    {
      format: "fp32",
      version: manifest.version,
      numel: manifest.numel,
      tensors: manifest.tensors,
      payload: Buffer.concat(parts),
    },
    spec,
  );
  if (paramsHash(params) !== manifest.paramsHash) {
    throw new Error("assembled weights do not match the manifest's parameter hash");
  }
  return params;
}

/** Merkle root over shard hashes: a single value to pin a whole checkpoint. */
export function shardMerkleRoot(shards: CheckpointShard[]): string {
  if (shards.length === 0) return sha256hex("empty");
  let level: Uint8Array[] = shards.map((shard) => Buffer.from(shard.hash, "hex"));
  while (level.length > 1) {
    const next: Buffer[] = [];
    for (let i = 0; i < level.length; i += 2) {
      const left = level[i] as Uint8Array;
      const right = level[i + 1] ?? left;
      next.push(sha256(Buffer.concat([left, right])));
    }
    level = next;
  }
  return Buffer.from(level[0] as Uint8Array).toString("hex");
}

/** Best-effort local disk usage of a run's checkpoints (for the dashboard). */
export async function checkpointBytes(dir: string, runId: string): Promise<number> {
  let total = 0;
  const versions = await fsp.readdir(path.join(dir, runId)).catch(() => []);
  for (const version of versions) {
    const files = await fsp.readdir(path.join(dir, runId, version)).catch(() => []);
    for (const file of files) {
      const stat = await fsp.stat(path.join(dir, runId, version, file)).catch(() => null);
      if (stat) total += stat.size;
    }
  }
  return total;
}

