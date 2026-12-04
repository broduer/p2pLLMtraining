/**
 * Transport: TCP listeners, outbound connections and the AlphaAI handshake.
 *
 * The handshake is plaintext *framed* JSON (kind 0, unsealed), then every frame
 * is sealed with AES-256-GCM under keys derived from an ephemeral X25519
 * exchange. Both endpoints sign the transcript with Ed25519, so a MITM that
 * substitutes any key or nonce is detected before a single message is accepted.
 *
 * There is no TLS here and no CA: peers authenticate each other by public key,
 * pinned per run or recorded on first use.
 */
import net from "node:net";
import {
  checkPin,
  deriveSessionKeys,
  type Identity,
  type PinSet,
  TrustStore,
  verifySignature,
  x25519Ephemeral,
  x25519WithRaw,
} from "./crypto.ts";
import {
  decodeUnsealedJson,
  encodeUnsealedJson,
  FrameReader,
  type JsonMessage,
  MAX_FRAME,
  type ParsedFrame,
  ProtocolError,
  SecureChannel,
  VERSION,
} from "./protocol.ts";
import { BandwidthLimiter } from "./scheduler.ts";
import { b64, randomBytes32, sha256hex, unb64, withTimeout } from "./util.ts";

export type Purpose = "join" | "peers" | "relay";

export interface PeerInfo {
  nodeId: string;
  /** Raw Ed25519 public key, base64. */
  ed: string;
  /** Raw X25519 public key, base64. */
  x: string;
  /** Remote address, for the dashboard. */
  addr: string;
}

export interface ConnectionHandlers {
  onMessage?: (message: JsonMessage) => void;
  onBlob?: (header: JsonMessage, blob: Buffer) => void;
  onClose?: (reason: string) => void;
}

const HANDSHAKE_MAX = 64 * 1024;

/* ── socket framing ────────────────────────────────────────────────── */

class FrameStream {
  readonly socket: net.Socket;
  #reader: FrameReader;
  #queue: ParsedFrame[] = [];
  #waiters: Array<(frame: ParsedFrame | null) => void> = [];
  #error: Error | null = null;
  #ended = false;
  bytesIn = 0;

  constructor(socket: net.Socket, maxFrame: number) {
    this.socket = socket;
    this.#reader = new FrameReader(maxFrame);

    socket.on("data", (chunk: Buffer) => {
      this.bytesIn += chunk.length;
      try {
        const frames = this.#reader.push(chunk);
        for (const frame of frames) this.#push(frame);
      } catch (error) {
        this.#fail(error as Error);
      }
    });
    socket.on("close", () => this.#end());
    socket.on("error", (error) => this.#fail(error));
  }

  #push(frame: ParsedFrame): void {
    const waiter = this.#waiters.shift();
    if (waiter) waiter(frame);
    else this.#queue.push(frame);
  }

  #fail(error: Error): void {
    if (this.#error === null) this.#error = error;
    this.#drain();
  }

  #end(): void {
    this.#ended = true;
    this.#drain();
  }

  #drain(): void {
    const waiters = this.#waiters;
    this.#waiters = [];
    for (const waiter of waiters) waiter(null);
    this.#queue = [];
  }

  next(timeoutMs = 0): Promise<ParsedFrame> {
    const queued = this.#queue.shift();
    if (queued) return Promise.resolve(queued);
    if (this.#error) return Promise.reject(this.#error);
    if (this.#ended) return Promise.reject(new ProtocolError("closed", "connection closed"));

    const pending = new Promise<ParsedFrame>((resolve, reject) => {
      this.#waiters.push((frame) => {
        if (frame) resolve(frame);
        else if (this.#error) reject(this.#error);
        else reject(new ProtocolError("closed", "connection closed"));
      });
    });

    return timeoutMs > 0 ? withTimeout(pending, timeoutMs, "handshake") : pending;
  }
}

class SocketWriter {
  readonly socket: net.Socket;
  #chain: Promise<void> = Promise.resolve();
  #closed = false;
  limiter: BandwidthLimiter | null;
  bytesOut = 0;

  constructor(socket: net.Socket, limiter: BandwidthLimiter | null) {
    this.socket = socket;
    this.limiter = limiter;
    socket.on("close", () => {
      this.#closed = true;
    });
    socket.on("error", () => {
      this.#closed = true;
    });
  }

  write(frame: Buffer): void {
    this.#chain = this.#chain
      .then(async () => {
        if (this.#closed || this.socket.destroyed) return;
        if (this.limiter) await this.limiter.take(frame.length);
        if (this.#closed || this.socket.destroyed) return;
        this.bytesOut += frame.length;
        if (!this.socket.write(frame)) {
          await new Promise<void>((resolve) => {
            const done = (): void => {
              this.socket.off("drain", done);
              this.socket.off("close", done);
              resolve();
            };
            this.socket.once("drain", done);
            this.socket.once("close", done);
          });
        }
      })
      .catch(() => {
        this.#closed = true;
        this.socket.destroy();
      });
  }

  async flush(): Promise<void> {
    await this.#chain.catch(() => undefined);
  }
}

/* ── a live, authenticated connection ─────────────────────────────── */

export class Connection {
  readonly peer: PeerInfo;
  readonly socket: net.Socket;
  readonly channel: SecureChannel;
  readonly #stream: FrameStream;
  readonly #writer: SocketWriter;
  #handlers: ConnectionHandlers = {};
  #closed = false;
  #reason = "";

  constructor(
    peer: PeerInfo,
    socket: net.Socket,
    channel: SecureChannel,
    stream: FrameStream,
    writer: SocketWriter,
  ) {
    this.peer = peer;
    this.socket = socket;
    this.channel = channel;
    this.#stream = stream;
    this.#writer = writer;
  }

  get closed(): boolean {
    return this.#closed;
  }

  get closeReason(): string {
    return this.#reason;
  }

  get bytesIn(): number {
    return this.#stream.bytesIn;
  }

  get bytesOut(): number {
    return this.#writer.bytesOut;
  }

  on(handlers: ConnectionHandlers): void {
    this.#handlers = handlers;
  }

  send(message: JsonMessage): void {
    if (this.#closed) return;
    try {
      this.#writer.write(this.channel.sealJson(message));
    } catch {
      this.close("send failed");
    }
  }

  sendBlob(header: JsonMessage, blob: Uint8Array): void {
    if (this.#closed) return;
    try {
      this.#writer.write(this.channel.sealBlob(header, blob));
    } catch {
      this.close("send failed");
    }
  }

  async flush(): Promise<void> {
    await this.#writer.flush();
  }

  close(reason = "closed by local node"): void {
    if (this.#closed) return;
    this.#closed = true;
    this.#reason = reason;
    this.socket.end();
    setTimeout(() => this.socket.destroy(), 250).unref?.();
    this.#handlers.onClose?.(reason);
  }

  /** Pump sealed frames into the handlers until the socket closes. */
  async pump(): Promise<void> {
    while (!this.#closed) {
      let frame: ParsedFrame;
      try {
        frame = await this.#stream.next();
      } catch (error) {
        if (!this.#closed) this.close((error as Error).message);
        return;
      }
      try {
        const opened = this.channel.open(frame.kind, frame.payload);
        if (frame.kind === 1) {
          const { header, blob } = opened as { header: JsonMessage; blob: Buffer };
          this.#handlers.onBlob?.(header, blob);
        } else {
          this.#handlers.onMessage?.(opened as JsonMessage);
        }
      } catch (error) {
        this.close(`bad frame: ${(error as Error).message}`);
        return;
      }
    }
  }
}

function transcriptOf(
  identity: Identity,
  ephClient: Buffer,
  ephServer: Buffer,
  statClient: Buffer,
  statServer: Buffer,
  edClient: Buffer,
  edServer: Buffer,
  nonceClient: Buffer,
  nonceServer: Buffer,
): Buffer {
  void identity;
  return Buffer.concat([
    Buffer.from(VERSION, "utf8"),
    ephClient,
    ephServer,
    statClient,
    statServer,
    edClient,
    edServer,
    nonceClient,
    nonceServer,
  ]);
}

/* ── client side ─────────────────────────────────────────────────── */

export interface ConnectOptions {
  host: string;
  port: number;
  identity: Identity;
  trust: TrustStore;
  pins?: PinSet;
  purpose?: Purpose;
  timeoutMs?: number;
  bandwidthKbps?: number;
}

export async function connect(options: ConnectOptions): Promise<Connection> {
  const timeoutMs = options.timeoutMs ?? 10_000;
  const purpose = options.purpose ?? "join";

  const socket = await withTimeout(
    new Promise<net.Socket>((resolve, reject) => {
      const s = net.connect({ host: options.host, port: options.port });
      s.setNoDelay(true);
      s.once("connect", () => resolve(s));
      s.once("error", reject);
    }),
    timeoutMs,
    "connect",
  );

  const stream = new FrameStream(socket, MAX_FRAME);
  const limiter =
    options.bandwidthKbps && options.bandwidthKbps > 0
      ? new BandwidthLimiter(options.bandwidthKbps)
      : null;
  const writer = new SocketWriter(socket, limiter);

  const ephemeral = x25519Ephemeral();
  const nonce = randomBytes32(16);

  try {
    writer.write(
      encodeUnsealedJson({
        t: "hello",
        v: VERSION,
        eph: b64(ephemeral.pub),
        stat: b64(options.identity.rawXPub),
        ed: b64(options.identity.rawEdPub),
        nonce: b64(nonce),
        purpose,
      }),
    );

    const ackFrame = await stream.next(timeoutMs);
    if (ackFrame.payload.length > HANDSHAKE_MAX) {
      throw new ProtocolError("bad_handshake", "oversized handshake frame");
    }
    const ack = decodeUnsealedJson(ackFrame.kind, ackFrame.payload);

    if (ack.t !== "hello_ack") {
      throw new ProtocolError("bad_handshake", `expected hello_ack, got ${String(ack.t)}`);
    }
    if (ack.v !== VERSION) {
      throw new ProtocolError("bad_handshake", `protocol version ${String(ack.v)}`);
    }

    const ephServer = unb64(String(ack.eph));
    const statServer = unb64(String(ack.stat));
    const edServer = unb64(String(ack.ed));
    const nonceServer = unb64(String(ack.nonce));
    if (ephServer.length !== 32 || statServer.length !== 32 || edServer.length !== 32) {
      throw new ProtocolError("bad_handshake", "server published an invalid key");
    }
    if (nonceServer.length < 16) throw new ProtocolError("bad_handshake", "server nonce is too short");

    const transcript = transcriptOf(
      options.identity,
      ephemeral.pub,
      ephServer,
      options.identity.rawXPub,
      statServer,
      options.identity.rawEdPub,
      edServer,
      nonce,
      nonceServer,
    );

    const shared = x25519WithRaw(ephemeral.priv, ephServer);
    const keys = deriveSessionKeys(shared, transcript);
    const channel = new SecureChannel(keys.c2s, keys.s2c);
    const peerNodeId = sha256hex(edServer);

    const pin = checkPin(options.pins ?? {}, peerNodeId, edServer);
    if (pin === "mismatch") {
      throw new ProtocolError("unknown_peer", `pinned key mismatch for ${peerNodeId.slice(0, 12)}`);
    }
    if (options.trust.check(peerNodeId, edServer) === "mismatch") {
      throw new ProtocolError("unknown_peer", `identity key changed for ${peerNodeId.slice(0, 12)}`);
    }
    if (options.trust.isBanned(peerNodeId)) {
      throw new ProtocolError("unknown_peer", `node ${peerNodeId.slice(0, 12)} is banned`);
    }

    writer.write(
      channel.sealJson({
        t: "auth",
        transcriptSig: b64(options.identity.sign(transcript)),
        nodeId: options.identity.nodeId,
        ts: Date.now(),
      }),
    );

    const okFrame = await stream.next(timeoutMs);
    if (okFrame.payload.length > HANDSHAKE_MAX) {
      throw new ProtocolError("bad_handshake", "oversized handshake frame");
    }
    if (okFrame.kind !== 0) throw new ProtocolError("bad_handshake", "expected a JSON auth reply");
    const ok = channel.open(0, okFrame.payload) as JsonMessage;

    if (ok.t === "error") {
      throw new ProtocolError(String(ok.code ?? "bad_handshake"), String(ok.message ?? "rejected"));
    }
    if (ok.t !== "auth_ok") throw new ProtocolError("bad_handshake", `expected auth_ok, got ${String(ok.t)}`);
    if (String(ok.nodeId ?? "") !== peerNodeId) {
      throw new ProtocolError("bad_handshake", "auth_ok nodeId does not match the signing key");
    }
    if (!verifySignature(edServer, transcript, unb64(String(ok.transcriptSig)))) {
      throw new ProtocolError("bad_handshake", "server transcript signature is invalid");
    }

    options.trust.remember(peerNodeId, edServer, statServer);
    await options.trust.save().catch(() => undefined);

    return new Connection(
      {
        nodeId: peerNodeId,
        ed: b64(edServer),
        x: b64(statServer),
        addr: `${socket.remoteAddress ?? "?"}:${socket.remotePort ?? 0}`,
      },
      socket,
      channel,
      stream,
      writer,
    );
  } catch (error) {
    socket.destroy();
    throw error instanceof ProtocolError
      ? error
      : new ProtocolError("bad_handshake", (error as Error).message);
  }
}

/* ── server side ─────────────────────────────────────────────────── */

export interface ServerOptions {
  host?: string;
  port?: number;
  identity: Identity;
  trust: TrustStore;
  pins?: PinSet;
  purpose?: Purpose;
  maxConns?: number;
  maxConnsPerIp?: number;
  handshakeTimeoutMs?: number;
  bandwidthKbps?: number;
  onConnection: (connection: Connection) => void | Promise<void>;
}

export class PeerServer {
  #server: net.Server | null = null;
  #connections = new Set<Connection>();
  #perIp = new Map<string, number>();
  readonly options: ServerOptions;
  readonly #limiter: BandwidthLimiter | null;
  readonly #purpose: Purpose;

  constructor(options: ServerOptions) {
    this.options = options;
    this.#purpose = options.purpose ?? "join";
    this.#limiter =
      options.bandwidthKbps && options.bandwidthKbps > 0
        ? new BandwidthLimiter(options.bandwidthKbps)
        : null;
  }

  get connections(): Connection[] {
    return [...this.#connections];
  }

  listen(): Promise<{ host: string; port: number }> {
    if (this.#server) throw new Error("server is already listening");

    const server = net.createServer({ pauseOnConnect: false }, (socket) => {
      void this.#accept(socket);
    });
    this.#server = server;

    return new Promise((resolve, reject) => {
      const onError = (error: Error): void => reject(error);
      server.once("error", onError);
      server.listen(
        this.options.port ?? 7755,
        this.options.host ?? "0.0.0.0",
        () => {
          server.off("error", onError);
          const address = server.address();
          const port = typeof address === "object" && address !== null ? address.port : 0;
          resolve({ host: this.options.host ?? "0.0.0.0", port });
        },
      );
    });
  }

  async close(): Promise<void> {
    for (const connection of this.#connections) connection.close("server shutting down");
    this.#connections.clear();
    this.#limiter?.close();
    const server = this.#server;
    this.#server = null;
    if (!server) return;

    await new Promise<void>((resolve) => {
      server.close(() => resolve());
      // A rejected or half-open connection must not keep the node alive: close
      // every remaining socket, including ones that never authenticated.
      const withClose = server as unknown as { closeAllConnections?: () => void };
      withClose.closeAllConnections?.();
      const timer = setTimeout(() => resolve(), 2000);
      timer.unref?.();
    });
  }

  async #accept(socket: net.Socket): Promise<void> {
    const ip = socket.remoteAddress ?? "?";
    const maxConns = this.options.maxConns ?? 128;
    const maxPerIp = this.options.maxConnsPerIp ?? 16;

    if (this.#connections.size >= maxConns) {
      socket.destroy();
      return;
    }
    const perIp = this.#perIp.get(ip) ?? 0;
    if (perIp >= maxPerIp) {
      socket.destroy();
      return;
    }
    this.#perIp.set(ip, perIp + 1);

    const releaseIp = (): void => {
      const current = (this.#perIp.get(ip) ?? 1) - 1;
      if (current <= 0) this.#perIp.delete(ip);
      else this.#perIp.set(ip, current);
    };
    socket.once("close", releaseIp);

    socket.setNoDelay(true);
    const stream = new FrameStream(socket, MAX_FRAME);
    const writer = new SocketWriter(socket, this.#limiter);
    const timeoutMs = this.options.handshakeTimeoutMs ?? 10_000;
    let channel: SecureChannel | null = null;

    const reject = async (code: string, message: string): Promise<void> => {
      try {
        if (channel) writer.write(channel.sealJson({ t: "error", code, message, fatal: true }));
        await writer.flush();
      } catch {
        /* the socket may already be gone */
      }
      socket.destroy();
    };

    try {
      const helloFrame = await stream.next(timeoutMs);
      if (helloFrame.payload.length > HANDSHAKE_MAX) {
        await reject("bad_handshake", "oversized handshake frame");
        return;
      }
      const hello = decodeUnsealedJson(helloFrame.kind, helloFrame.payload);
      if (hello.t !== "hello" || hello.v !== VERSION) {
        await reject("bad_handshake", "unsupported handshake");
        return;
      }

      const ephClient = unb64(String(hello.eph));
      const statClient = unb64(String(hello.stat));
      const edClient = unb64(String(hello.ed));
      const nonceClient = unb64(String(hello.nonce));
      if (ephClient.length !== 32 || statClient.length !== 32 || edClient.length !== 32) {
        await reject("bad_handshake", "client published an invalid key");
        return;
      }
      if (nonceClient.length < 16) {
        await reject("bad_handshake", "client nonce is too short");
        return;
      }

      const ephemeral = x25519Ephemeral();
      const nonceServer = randomBytes32(16);
      writer.write(
        encodeUnsealedJson({
          t: "hello_ack",
          v: VERSION,
          eph: b64(ephemeral.pub),
          stat: b64(this.options.identity.rawXPub),
          ed: b64(this.options.identity.rawEdPub),
          nonce: b64(nonceServer),
          purpose: this.#purpose,
        }),
      );

      const transcript = transcriptOf(
        this.options.identity,
        ephClient,
        ephemeral.pub,
        statClient,
        this.options.identity.rawXPub,
        edClient,
        this.options.identity.rawEdPub,
        nonceClient,
        nonceServer,
      );

      const shared = x25519WithRaw(ephemeral.priv, ephClient);
      const keys = deriveSessionKeys(shared, transcript);
      channel = new SecureChannel(keys.s2c, keys.c2s);

      const authFrame = await stream.next(timeoutMs);
      if (authFrame.payload.length > HANDSHAKE_MAX || authFrame.kind !== 0) {
        await reject("bad_handshake", "invalid auth frame");
        return;
      }
      const auth = channel.open(0, authFrame.payload) as JsonMessage;
      if (auth.t !== "auth") {
        await reject("bad_handshake", "expected auth");
        return;
      }
      if (!verifySignature(edClient, transcript, unb64(String(auth.transcriptSig)))) {
        await reject("bad_handshake", "transcript signature is invalid");
        return;
      }

      const nodeId = sha256hex(edClient);
      if (String(auth.nodeId ?? "") !== nodeId) {
        await reject("bad_handshake", "auth nodeId does not match the signing key");
        return;
      }

      if (checkPin(this.options.pins ?? {}, nodeId, edClient) === "mismatch") {
        await reject("unknown_peer", `pinned key mismatch for ${nodeId.slice(0, 12)}`);
        return;
      }
      if (this.options.trust.isBanned(nodeId)) {
        await reject("unknown_peer", `node ${nodeId.slice(0, 12)} is banned`);
        return;
      }
      if (this.options.trust.check(nodeId, edClient) === "mismatch") {
        await reject("unknown_peer", `identity key changed for ${nodeId.slice(0, 12)}`);
        return;
      }

      writer.write(
        channel.sealJson({
          t: "auth_ok",
          transcriptSig: b64(this.options.identity.sign(transcript)),
          nodeId: this.options.identity.nodeId,
          ts: Date.now(),
          serverTime: Date.now(),
        }),
      );

      this.options.trust.remember(nodeId, edClient, statClient);
      await this.options.trust.save().catch(() => undefined);

      const connection = new Connection(
        {
          nodeId,
          ed: b64(edClient),
          x: b64(statClient),
          addr: `${socket.remoteAddress ?? "?"}:${socket.remotePort ?? 0}`,
        },
        socket,
        channel,
        stream,
        writer,
      );

      this.#connections.add(connection);
      socket.once("close", () => {
        this.#connections.delete(connection);
      });

      await this.options.onConnection(connection);
    } catch (error) {
      const message = (error as Error).message;
      if (channel) await reject("bad_handshake", message);
      else socket.destroy();
    }
  }
}
