/**
 * Frame codec and the sealed channel.
 *
 *   frame   := u32BE(len) ‖ u8(kind) ‖ payload
 *   kind 0  := UTF-8 JSON (handshake messages, unsealed; sealed ones start 0x02)
 *   kind 1  := u32BE(headerLen) ‖ UTF-8 JSON header ‖ raw blob
 *
 * A sealed payload is `0x02 ‖ nonce[12] ‖ ciphertext ‖ tag[16]`, with
 * `nonce = u32BE(seq) ‖ salt[8]` and `AAD = u32BE(seq) ‖ u8(kind)`.
 *
 * The receiver rejects any frame whose sequence does not advance, so a recorded
 * frame cannot be replayed and a reflected frame cannot be opened: the two
 * directions use different keys.
 */
import crypto from "node:crypto";

export const VERSION = "alphaai/1";
export const MAX_FRAME = 64 * 1024 * 1024;

export type FrameKind = 0 | 1;

export type JsonMessage = Record<string, unknown> & { t: string };

export class ProtocolError extends Error {
  readonly code: string;
  constructor(code: string, message: string) {
    super(message);
    this.code = code;
    this.name = "ProtocolError";
  }
}

export interface ParsedFrame {
  kind: FrameKind;
  payload: Buffer;
}

/** Encode one frame: length prefix, kind byte, payload. */
export function encodeFrame(kind: FrameKind, payload: Uint8Array): Buffer {
  if (payload.length < 1) throw new ProtocolError("bad_frame", "empty payload");
  if (payload.length > MAX_FRAME) throw new ProtocolError("bad_frame", "payload exceeds MAX_FRAME");
  const header = Buffer.alloc(5);
  header.writeUInt32BE(payload.length, 0);
  header.writeUInt8(kind, 4);
  return Buffer.concat([header, Buffer.from(payload)]);
}

/** Incremental frame decoder. Rejects impossible lengths before allocating. */
export class FrameReader {
  #buf: Buffer = Buffer.alloc(0);
  readonly maxFrame: number;

  constructor(maxFrame: number = MAX_FRAME) {
    this.maxFrame = maxFrame;
  }

  get pending(): number {
    return this.#buf.length;
  }

  reset(): void {
    this.#buf = Buffer.alloc(0);
  }

  push(chunk: Uint8Array): ParsedFrame[] {
    this.#buf = this.#buf.length === 0 ? Buffer.from(chunk) : Buffer.concat([this.#buf, chunk]);
    const frames: ParsedFrame[] = [];

    while (this.#buf.length >= 5) {
      const len = this.#buf.readUInt32BE(0);
      if (len < 1) throw new ProtocolError("bad_frame", "zero-length frame");
      if (len > this.maxFrame) {
        throw new ProtocolError("bad_frame", `frame of ${len} bytes exceeds the ${this.maxFrame} ceiling`);
      }
      if (this.#buf.length < 5 + len) break;
      const kind = this.#buf.readUInt8(4);
      if (kind !== 0 && kind !== 1) {
        throw new ProtocolError("bad_frame", `unknown frame kind ${kind}`);
      }
      const payload = this.#buf.subarray(5, 5 + len);
      this.#buf = this.#buf.subarray(5 + len);
      frames.push({ kind, payload });
    }

    return frames;
  }
}

/** Body of a JSON payload: `u32BE(headerLen) ‖ header ‖ blob`. */
export function encodeBlobBody(header: JsonMessage, blob: Uint8Array): Buffer {
  const json = Buffer.from(JSON.stringify(header), "utf8");
  const prefix = Buffer.alloc(4);
  prefix.writeUInt32BE(json.length, 0);
  return Buffer.concat([prefix, json, Buffer.from(blob)]);
}

export function decodeBlobBody(body: Uint8Array): { header: JsonMessage; blob: Buffer } {
  const buf = Buffer.from(body);
  if (buf.length < 4) throw new ProtocolError("bad_frame", "blob body is too short");
  const headerLen = buf.readUInt32BE(0);
  if (headerLen < 2 || headerLen > buf.length - 4) {
    throw new ProtocolError("bad_frame", `invalid blob header length ${headerLen}`);
  }
  let header: JsonMessage;
  try {
    header = JSON.parse(buf.subarray(4, 4 + headerLen).toString("utf8")) as JsonMessage;
  } catch {
    throw new ProtocolError("bad_frame", "blob header is not JSON");
  }
  return { header, blob: buf.subarray(4 + headerLen) };
}

export function decodeJsonBody(body: Uint8Array): JsonMessage {
  try {
    const value = JSON.parse(Buffer.from(body).toString("utf8")) as unknown;
    if (typeof value !== "object" || value === null || typeof (value as JsonMessage).t !== "string") {
      throw new ProtocolError("bad_frame", "message without a type");
    }
    return value as JsonMessage;
  } catch (error) {
    if (error instanceof ProtocolError) throw error;
    throw new ProtocolError("bad_frame", "message is not JSON");
  }
}

/**
 * A keyed channel: one instance per direction pair. The constructor takes both
 * keys, so each side seals with its own outgoing key and opens with the peer's.
 */
export class SecureChannel {
  readonly #sendKey: Buffer;
  readonly #recvKey: Buffer;
  #sendSeq = 0;
  #recvSeq = -1;
  readonly #sendSalt: Buffer = crypto.randomBytes(8);
  #received = 0;

  constructor(sendKey: Uint8Array, recvKey: Uint8Array) {
    this.#sendKey = Buffer.from(sendKey);
    this.#recvKey = Buffer.from(recvKey);
  }

  get seqOut(): number {
    return this.#sendSeq;
  }

  get seqIn(): number {
    return this.#recvSeq;
  }

  get bytesIn(): number {
    return this.#received;
  }

  /** Seal a JSON message into one frame. */
  sealJson(message: JsonMessage): Buffer {
    return this.#seal(0, Buffer.from(JSON.stringify(message), "utf8"));
  }

  /** Seal a header + raw blob into one frame. */
  sealBlob(header: JsonMessage, blob: Uint8Array): Buffer {
    return this.#seal(1, encodeBlobBody(header, blob));
  }

  /** Open a sealed frame. Throws `ProtocolError` for replays and bad tags. */
  open(kind: FrameKind, payload: Uint8Array): JsonMessage | { header: JsonMessage; blob: Buffer } {
    const body = this.#openBody(kind, payload);
    return kind === 1 ? decodeBlobBody(body) : decodeJsonBody(body);
  }

  #seal(kind: FrameKind, body: Buffer): Buffer {
    if (body.length > MAX_FRAME - 64) throw new ProtocolError("bad_frame", "message too large");
    const seq = this.#sendSeq;
    this.#sendSeq += 1;

    const nonce = Buffer.alloc(12);
    nonce.writeUInt32BE(seq, 0);
    this.#sendSalt.copy(nonce, 4);

    const cipher = crypto.createCipheriv("aes-256-gcm", this.#sendKey, nonce, { authTagLength: 16 });
    cipher.setAAD(aad(seq, kind));
    const ciphertext = Buffer.concat([cipher.update(body), cipher.final()]);
    const tag = cipher.getAuthTag();

    const sealed = Buffer.concat([Buffer.from([0x02]), nonce, ciphertext, tag]);
    return encodeFrame(kind, sealed);
  }

  #openBody(kind: FrameKind, payload: Uint8Array): Buffer {
    this.#received += payload.length;
    const buf = Buffer.from(payload);

    if (buf.length < 1 + 12 + 16 + 1) throw new ProtocolError("bad_frame", "sealed payload too short");
    if (buf[0] !== 0x02) throw new ProtocolError("bad_frame", "sealed payload has no 0x02 prefix");

    const nonce = buf.subarray(1, 13);
    const tag = buf.subarray(buf.length - 16);
    const ciphertext = buf.subarray(13, buf.length - 16);
    const seq = nonce.readUInt32BE(0);

    if (seq <= this.#recvSeq) {
      throw new ProtocolError("replay", `frame sequence ${seq} does not advance past ${this.#recvSeq}`);
    }

    const decipher = crypto.createDecipheriv("aes-256-gcm", this.#recvKey, nonce, { authTagLength: 16 });
    decipher.setAAD(aad(seq, kind));
    decipher.setAuthTag(tag);

    let body: Buffer;
    try {
      body = Buffer.concat([decipher.update(ciphertext), decipher.final()]);
    } catch {
      throw new ProtocolError("bad_frame", "frame authentication failed");
    }

    this.#recvSeq = seq;
    return body;
  }
}

function aad(seq: number, kind: FrameKind): Buffer {
  const buf = Buffer.alloc(5);
  buf.writeUInt32BE(seq, 0);
  buf.writeUInt8(kind, 4);
  return buf;
}

/**
 * Handshake helpers: the transcript binds the version, both ephemeral keys, both
 * static keys, both signing keys and both nonces. Any MITM substitution changes
 * the transcript, so the Ed25519 signature check fails.
 */
export function handshakeTranscript(parts: {
  ephClient: Uint8Array;
  ephServer: Uint8Array;
  statClient: Uint8Array;
  statServer: Uint8Array;
  edClient: Uint8Array;
  edServer: Uint8Array;
  nonceClient: Uint8Array;
  nonceServer: Uint8Array;
}): Buffer {
  return Buffer.concat([
    Buffer.from(VERSION, "utf8"),
    Buffer.from(parts.ephClient),
    Buffer.from(parts.ephServer),
    Buffer.from(parts.statClient),
    Buffer.from(parts.statServer),
    Buffer.from(parts.edClient),
    Buffer.from(parts.edServer),
    Buffer.from(parts.nonceClient),
    Buffer.from(parts.nonceServer),
  ]);
}

/** Unsealed frames are only legal for the handshake, before any keys exist. */
export function decodeUnsealedJson(kind: FrameKind, payload: Uint8Array): JsonMessage {
  if (kind !== 0) throw new ProtocolError("bad_handshake", "handshake frames must be JSON");
  if (payload.length > 0 && payload[0] === 0x02) {
    throw new ProtocolError("bad_handshake", "handshake frame must not be sealed");
  }
  return decodeJsonBody(payload);
}

export function encodeUnsealedJson(message: JsonMessage): Buffer {
  return encodeFrame(0, Buffer.from(JSON.stringify(message), "utf8"));
}
