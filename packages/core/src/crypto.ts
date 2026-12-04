/**
 * Node identity, session keys, invite tokens and the trust store.
 *
 * Identity: Ed25519 for signatures + X25519 for key agreement. `nodeId` is the
 * SHA-256 of the raw Ed25519 public key, so two nodes with the same identity
 * cannot disagree about who they are.
 *
 * There is no CA here on purpose: peers authenticate each other by pinned public
 * key, and the handshake transcript is signed by both sides.
 */
import crypto from "node:crypto";
import path from "node:path";
import {
  b64,
  b64url,
  ensureDir,
  nowMs,
  randomBytes32,
  readJson,
  sha256,
  sha256hex,
  timingSafeEqual,
  unb64,
  unb64url,
  writeJson,
  alphaaiHome,
} from "./util.ts";

const ED_SPKI_PREFIX = Buffer.from("302a300506032b6570032100", "hex");
const X_SPKI_PREFIX = Buffer.from("302a300506032b656e032100", "hex");

export interface IdentityFile {
  edPriv: string;
  edPub: string;
  xPriv: string;
  xPub: string;
  nodeId: string;
  createdAt: number;
}

export interface SessionKeys {
  c2s: Buffer;
  s2c: Buffer;
}

/** A loaded identity with live KeyObjects. */
export class Identity {
  readonly nodeId: string;
  readonly edPriv: crypto.KeyObject;
  readonly edPub: crypto.KeyObject;
  readonly xPriv: crypto.KeyObject;
  readonly xPub: crypto.KeyObject;
  readonly rawEdPub: Buffer;
  readonly rawXPub: Buffer;
  readonly createdAt: number;
  readonly file: string;

  constructor(file: string, data: IdentityFile) {
    this.file = file;
    this.createdAt = data.createdAt;
    this.edPriv = crypto.createPrivateKey({ key: unb64(data.edPriv), format: "der", type: "pkcs8" });
    this.edPub = crypto.createPublicKey({ key: unb64(data.edPub), format: "der", type: "spki" });
    this.xPriv = crypto.createPrivateKey({ key: unb64(data.xPriv), format: "der", type: "pkcs8" });
    this.xPub = crypto.createPublicKey({ key: unb64(data.xPub), format: "der", type: "spki" });
    this.rawEdPub = Buffer.from(this.edPub.export({ format: "der", type: "spki" })).subarray(-32);
    this.rawXPub = Buffer.from(this.xPub.export({ format: "der", type: "spki" })).subarray(-32);
    this.nodeId = data.nodeId;
  }

  /** Short, human-friendly fingerprint for logs and the dashboard. */
  fingerprint(): string {
    return sha256hex(this.rawEdPub).slice(0, 12);
  }

  sign(data: Uint8Array): Buffer {
    return crypto.sign(null, data, this.edPriv);
  }

  static toFile(identity: Identity): IdentityFile {
    return {
      edPriv: b64(identity.edPriv.export({ format: "der", type: "pkcs8" })),
      edPub: b64(identity.edPub.export({ format: "der", type: "spki" })),
      xPriv: b64(identity.xPriv.export({ format: "der", type: "pkcs8" })),
      xPub: b64(identity.xPub.export({ format: "der", type: "spki" })),
      nodeId: identity.nodeId,
      createdAt: identity.createdAt,
    };
  }
}

function generatePair(): { privDer: Buffer; pubDer: Buffer } {
  const { privateKey, publicKey } = crypto.generateKeyPairSync("ed25519");
  return {
    privDer: Buffer.from(privateKey.export({ format: "der", type: "pkcs8" })),
    pubDer: Buffer.from(publicKey.export({ format: "der", type: "spki" })),
  };
}

function generateXPair(): { privDer: Buffer; pubDer: Buffer } {
  const { privateKey, publicKey } = crypto.generateKeyPairSync("x25519");
  return {
    privDer: Buffer.from(privateKey.export({ format: "der", type: "pkcs8" })),
    pubDer: Buffer.from(publicKey.export({ format: "der", type: "spki" })),
  };
}

export function identityPath(): string {
  return path.join(alphaaiHome(), "identity.json");
}

/** Load this machine's identity, generating it on first use. */
export async function loadIdentity(file: string = identityPath()): Promise<Identity> {
  const existing = await readJson<IdentityFile | undefined>(file, undefined);
  if (existing && existing.nodeId && existing.edPriv && existing.xPriv) {
    return new Identity(file, existing);
  }
  const ed = generatePair();
  const x = generateXPair();
  const rawEd = ed.pubDer.subarray(-32);
  const data: IdentityFile = {
    edPriv: b64(ed.privDer),
    edPub: b64(ed.pubDer),
    xPriv: b64(x.privDer),
    xPub: b64(x.pubDer),
    nodeId: sha256hex(rawEd),
    createdAt: nowMs(),
  };
  await ensureDir(path.dirname(file));
  await writeJson(file, data, 0o600);
  return new Identity(file, data);
}

/* ── public keys and verification ───────────────────────────────────── */

export function edPublicKey(rawEdPub: Uint8Array): crypto.KeyObject {
  return crypto.createPublicKey({
    key: Buffer.concat([ED_SPKI_PREFIX, Buffer.from(rawEdPub)]),
    format: "der",
    type: "spki",
  });
}

export function xPublicKey(rawXPub: Uint8Array): crypto.KeyObject {
  return crypto.createPublicKey({
    key: Buffer.concat([X_SPKI_PREFIX, Buffer.from(rawXPub)]),
    format: "der",
    type: "spki",
  });
}

export function verifySignature(
  rawEdPub: Uint8Array,
  data: Uint8Array,
  signature: Uint8Array,
): boolean {
  try {
    return crypto.verify(null, data, edPublicKey(rawEdPub), signature);
  } catch {
    return false;
  }
}

/** X25519 shared secret for our private key against a peer's raw public key. */
export function x25519Shared(identity: Identity, rawPeerXPub: Uint8Array): Buffer {
  return crypto.diffieHellman({
    privateKey: identity.xPriv,
    publicKey: xPublicKey(rawPeerXPub),
  });
}

export function x25519Ephemeral(): { priv: Buffer; pub: Buffer } {
  const pair = crypto.generateKeyPairSync("x25519");
  const priv = Buffer.from(pair.privateKey.export({ format: "der", type: "pkcs8" })).subarray(-32);
  const pub = Buffer.from(pair.publicKey.export({ format: "der", type: "spki" })).subarray(-32);
  return { priv, pub };
}

export function x25519WithRaw(rawPriv: Uint8Array, rawPeerPub: Uint8Array): Buffer {
  const privKey = crypto.createPrivateKey({
    key: Buffer.concat([Buffer.from("302e020100300506032b656e04220420", "hex"), Buffer.from(rawPriv)]),
    format: "der",
    type: "pkcs8",
  });
  return crypto.diffieHellman({ privateKey: privKey, publicKey: xPublicKey(rawPeerPub) });
}

/** HKDF-SHA256 with explicit salt and info, 32 bytes. */
export function hkdf(ikm: Uint8Array, salt: Uint8Array, info: string): Buffer {
  return Buffer.from(crypto.hkdfSync("sha256", ikm, salt, Buffer.from(info, "utf8"), 32));
}

/** Separate keys per direction: a sealed frame cannot be reflected back. */
export function deriveSessionKeys(shared: Uint8Array, transcript: Uint8Array): SessionKeys {
  const salt = sha256(transcript);
  const key = hkdf(shared, salt, "alphaai session v1");
  return {
    c2s: hkdf(key, salt, "alphaai c2s v1"),
    s2c: hkdf(key, salt, "alphaai s2c v1"),
  };
}

/* ── invite tokens ────────────────────────────────────────────────── */

export interface Invite {
  runId: string;
  expiresAt: number;
  hmac: Buffer;
}

export function createInvite(
  runSecret: Uint8Array,
  runId: string,
  nodeId: string,
  ttlMs = 7 * 24 * 3600 * 1000,
): string {
  const expiresAt = nowMs() + Math.max(1000, ttlMs);
  const mac = crypto
    .createHmac("sha256", runSecret)
    .update(`${runId}|${nodeId}|${expiresAt}`)
    .digest();
  return `${runId}.${expiresAt.toString(36)}.${b64url(mac)}`;
}

export function parseInvite(token: string): Invite | null {
  const parts = token.trim().split(".");
  if (parts.length !== 3) return null;
  const runId = parts[0] as string;
  const expiry = Number.parseInt(parts[1] as string, 36);
  if (!Number.isFinite(expiry)) return null;
  let mac: Buffer;
  try {
    mac = unb64url(parts[2] as string);
  } catch {
    return null;
  }
  if (mac.length !== 32) return null;
  return { runId, expiresAt: expiry, hmac: mac };
}

export function verifyInvite(
  runSecret: Uint8Array,
  token: string,
  nodeId: string,
): { ok: boolean; reason?: string } {
  const invite = parseInvite(token);
  if (!invite) return { ok: false, reason: "malformed invite" };
  if (invite.expiresAt < nowMs()) return { ok: false, reason: "invite expired" };
  const expected = crypto
    .createHmac("sha256", runSecret)
    .update(`${invite.runId}|${nodeId}|${invite.expiresAt}`)
    .digest();
  if (!timingSafeEqual(expected, invite.hmac)) return { ok: false, reason: "invite signature mismatch" };
  return { ok: true };
}

/* ── trust store ──────────────────────────────────────────────────── */

export interface TrustEntry {
  /** Raw Ed25519 public key, base64. */
  ed: string;
  /** Raw X25519 public key, base64, when the peer has advertised one. */
  x?: string;
  firstSeen: number;
  lastSeen: number;
  runs: string[];
  banned: boolean;
  strikes: number;
}

export interface TrustFile {
  version: 1;
  peers: Record<string, TrustEntry>;
}

export class TrustStore {
  readonly file: string;
  peers: Record<string, TrustEntry>;
  #dirty = false;

  constructor(file: string, peers: Record<string, TrustEntry> = {}) {
    this.file = file;
    this.peers = peers;
  }

  static path(): string {
    return path.join(alphaaiHome(), "trust.json");
  }

  static async load(file: string = TrustStore.path()): Promise<TrustStore> {
    const data = await readJson<TrustFile>(file, { version: 1, peers: {} });
    return new TrustStore(file, data.peers ?? {});
  }

  async save(): Promise<void> {
    if (!this.#dirty) return;
    await writeJson(this.file, { version: 1, peers: this.peers } satisfies TrustFile);
    this.#dirty = false;
  }

  get(nodeId: string): TrustEntry | undefined {
    return this.peers[nodeId];
  }

  /**
   * Check a peer's key.
   * - `known`: same key as before.
   * - `new`: never seen before (trust on first use).
   * - `mismatch`: a different key for a known identity — always refused.
   */
  check(nodeId: string, rawEdPub: Uint8Array): "known" | "new" | "mismatch" {
    const entry = this.peers[nodeId];
    if (!entry) return "new";
    return timingSafeEqual(unb64(entry.ed), rawEdPub) ? "known" : "mismatch";
  }

  remember(nodeId: string, rawEdPub: Uint8Array, rawXPub?: Uint8Array, runId?: string): void {
    const existing = this.peers[nodeId];
    const now = nowMs();
    if (existing) {
      existing.lastSeen = now;
      if (rawXPub) existing.x = b64(rawXPub);
      if (runId && !existing.runs.includes(runId)) existing.runs.push(runId);
      this.#dirty = true;
      return;
    }
    this.peers[nodeId] = {
      ed: b64(rawEdPub),
      ...(rawXPub ? { x: b64(rawXPub) } : {}),
      firstSeen: now,
      lastSeen: now,
      runs: runId ? [runId] : [],
      banned: false,
      strikes: 0,
    };
    this.#dirty = true;
  }

  strike(nodeId: string, reason: string): number {
    const entry = this.peers[nodeId];
    if (!entry) return 0;
    entry.strikes += 1;
    entry.lastSeen = nowMs();
    void reason;
    if (entry.strikes >= 3) entry.banned = true;
    this.#dirty = true;
    return entry.strikes;
  }

  ban(nodeId: string): void {
    const entry = this.peers[nodeId];
    if (!entry) return;
    entry.banned = true;
    this.#dirty = true;
  }

  isBanned(nodeId: string): boolean {
    return this.peers[nodeId]?.banned === true;
  }
}

/** Pinned `nodeId → raw Ed25519` map for a run manifest. */
export type PinSet = Record<string, string>;

export function checkPin(
  pins: PinSet,
  nodeId: string,
  rawEdPub: Uint8Array,
): "absent" | "ok" | "mismatch" {
  const pinned = pins[nodeId];
  if (pinned === undefined) return "absent";
  return timingSafeEqual(unb64(pinned), rawEdPub) ? "ok" : "mismatch";
}

/** Optional proof-of-work admission: leading zero bits over a nonce. */
export function powSolve(nodeId: string, runId: string, bits: number): string | null {
  if (bits <= 0) return null;
  const target = BigInt(1) << BigInt(bits);
  for (let attempt = 0; attempt < 50_000_000; attempt += 1) {
    const nonce = `${randomBytes32(8).toString("hex")}:${attempt}`;
    const digest = sha256(`${nodeId}|${runId}|${nonce}`);
    let value = 0n;
    for (const byte of digest) value = (value << 8n) | BigInt(byte);
    if (value % (BigInt(1) << BigInt(256)) < target) return nonce;
  }
  return null;
}

export function powVerify(nodeId: string, runId: string, nonce: string, bits: number): boolean {
  if (bits <= 0) return true;
  const digest = sha256(`${nodeId}|${runId}|${nonce}`);
  let value = 0n;
  for (const byte of digest) value = (value << 8n) | BigInt(byte);
  return value < BigInt(1) << BigInt(256 - bits);
}
