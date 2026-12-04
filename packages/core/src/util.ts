/**
 * Small, boring helpers shared by the control plane: paths, atomic writes,
 * hashing, encoding, a seeded PRNG, formatting, and a JSON-lines logger.
 *
 * Nothing here knows about AlphaAI specifically.
 */
import { createHash, createHmac, randomBytes, randomUUID } from "node:crypto";
import fs from "node:fs";
import fsp from "node:fs/promises";
import os from "node:os";
import path from "node:path";

export const utf8 = new TextEncoder();
export const utf8d = new TextDecoder();

export const sleep = (ms: number): Promise<void> =>
  new Promise((resolve) => setTimeout(resolve, Math.max(0, ms)));

export const nowMs = (): number => Date.now();
export const nowIso = (): string => new Date().toISOString();
export const uuid = (): string => randomUUID();

const warnedOnce = new Set<string>();

function warnRename(key: string, message: string): void {
  if (warnedOnce.has(key)) return;
  warnedOnce.add(key);
  process.emitWarning(message, "AlphaAIRenameWarning");
}

/**
 * The node's home. The pre-rename names (`WEFT_DIR`, `~/.weft`) are still
 * honoured for one release, so a rename cannot silently mint a new identity and
 * orphan the old runs, trust store and checkpoints. Both cases warn instead of
 * failing, and the new names win when both exist.
 */
export function alphaaiHome(): string {
  const override = process.env["ALPHAAI_DIR"];
  if (override && override.trim() !== "") return path.resolve(override.trim());

  const legacyDir = process.env["WEFT_DIR"];
  if (legacyDir && legacyDir.trim() !== "") {
    warnRename("WEFT_DIR", "WEFT_DIR is the pre-rename name; rename it to ALPHAAI_DIR");
    return path.resolve(legacyDir.trim());
  }

  const current = path.join(os.homedir(), ".alphaai");
  const legacy = path.join(os.homedir(), ".weft");
  if (!fs.existsSync(current) && fs.existsSync(legacy)) {
    warnRename("HOME", "reading ~/.weft; move it to ~/.alphaai so the old name is not required");
    return legacy;
  }
  return current;
}

export async function ensureDir(dir: string, mode = 0o700): Promise<void> {
  await fsp.mkdir(dir, { recursive: true, mode });
}

/**
 * Write a file atomically: a sibling temp file, then rename. A crash leaves the
 * old file intact and a leftover `.tmp` file, never a half-written JSON document.
 */
const TRANSIENT_RENAME = new Set(["EPERM", "EACCES", "EBUSY", "ENOTEMPTY"]);

/**
 * Windows refuses a rename while a reader (the dashboard, an editor, antivirus)
 * holds the target open, so back off briefly and retry. Without this a plain
 * read races every atomic write and the write fails with EPERM.
 */
async function moveWithRetry(from: string, to: string): Promise<void> {
  let last: unknown = null;
  for (let attempt = 0; attempt < 6; attempt += 1) {
    try {
      await fsp.rename(from, to);
      return;
    } catch (error) {
      last = error;
      const code = (error as NodeJS.ErrnoException).code ?? "";
      if (!TRANSIENT_RENAME.has(code)) break;
      await sleep(10 * 2 ** attempt);
    }
  }
  await fsp.rm(from, { force: true }).catch(() => undefined);
  throw last;
}

export async function writeFileAtomic(
  file: string,
  data: string | Uint8Array,
  mode = 0o600,
): Promise<void> {
  await ensureDir(path.dirname(file));
  const tmp = `${file}.${process.pid}.${randomBytes(4).toString("hex")}.tmp`;
  try {
    const handle = await fsp.open(tmp, "w", mode);
    try {
      await handle.writeFile(data);
      // Flush the temp file before the rename, so a crash cannot leave a hole.
      await handle.sync();
    } finally {
      await handle.close();
    }
  } catch (error) {
    await fsp.rm(tmp, { force: true }).catch(() => undefined);
    throw error;
  }
  await moveWithRetry(tmp, file);
}

export async function readText(file: string): Promise<string | null> {
  try {
    return await fsp.readFile(file, "utf8");
  } catch {
    return null;
  }
}

/** Read JSON, returning `fallback` when the file is missing. Throws when corrupt. */
export async function readJson<T>(file: string, fallback: T): Promise<T> {
  const raw = await readText(file);
  if (raw === null || raw.trim() === "") return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch (error) {
    throw new Error(`corrupt JSON in ${file}: ${(error as Error).message}`);
  }
}

/** Read JSON, returning `undefined` for missing *or* corrupt files. */
export async function readJsonSafe<T>(file: string): Promise<T | undefined> {
  try {
    return await readJson<T>(file, undefined as unknown as T);
  } catch {
    return undefined;
  }
}

export async function writeJson(file: string, value: unknown, mode = 0o600): Promise<void> {
  await writeFileAtomic(file, `${JSON.stringify(value, null, 2)}\n`, mode);
}

export async function exists(file: string): Promise<boolean> {
  try {
    await fsp.access(file);
    return true;
  } catch {
    return false;
  }
}

export function existsSync(file: string): boolean {
  return fs.existsSync(file);
}

export function mkdirSync(dir: string, mode = 0o700): void {
  fs.mkdirSync(dir, { recursive: true, mode });
}

export async function listDir(dir: string): Promise<string[]> {
  try {
    return await fsp.readdir(dir);
  } catch {
    return [];
  }
}

/* ── hashing and encoding ──────────────────────────────────────────────── */

export const sha256 = (data: Uint8Array | string): Buffer =>
  createHash("sha256").update(data).digest();

export const sha256hex = (data: Uint8Array | string): string =>
  sha256(data).toString("hex");

export const hmac = (key: Uint8Array, data: Uint8Array | string): Buffer =>
  createHmac("sha256", key).update(data).digest();

export const b64 = (bytes: Uint8Array): string => Buffer.from(bytes).toString("base64");
export const unb64 = (text: string): Buffer => Buffer.from(text, "base64");
export const b64url = (bytes: Uint8Array): string => Buffer.from(bytes).toString("base64url");
export const unb64url = (text: string): Buffer => Buffer.from(text, "base64url");

export const randomBytes32 = (n = 32): Buffer => randomBytes(n);

/** Constant-time equality for secrets (tokens, macs). */
export function timingSafeEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i += 1) diff |= (a[i] as number) ^ (b[i] as number);
  return diff === 0;
}

/* ── seeded PRNG ──────────────────────────────────────────────────────── */

/**
 * mulberry32, seeded from SHA-256 of a string or an integer. Deterministic across
 * platforms and releases: peers must derive the same batches from the same round.
 */
export class Rng {
  #state: number;

  constructor(seed: string | number) {
    if (typeof seed === "number") {
      this.#state = seed >>> 0;
    } else {
      const digest = sha256(seed);
      this.#state = digest.readUInt32BE(0);
    }
    if (this.#state === 0) this.#state = 0x9e3779b9;
  }

  /** Uniform in [0, 1). */
  next(): number {
    this.#state = (this.#state + 0x6d2b79f5) | 0;
    let t = this.#state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** Uniform integer in [0, maxExclusive). */
  int(maxExclusive: number): number {
    if (maxExclusive <= 1) return 0;
    return Math.floor(this.next() * maxExclusive);
  }

  /** Uniform integer in [min, maxExclusive). */
  range(min: number, maxExclusive: number): number {
    return min + this.int(Math.max(1, maxExclusive - min));
  }

  /** Fisher–Yates shuffle, in place, using this generator. */
  shuffle<T>(items: T[]): T[] {
    for (let i = items.length - 1; i > 0; i -= 1) {
      const j = this.int(i + 1);
      const a = items[i] as T;
      const b = items[j] as T;
      items[i] = b;
      items[j] = a;
    }
    return items;
  }

  /** Deterministic sample of `k` indices from [0, n), without replacement. */
  sample(n: number, k: number): number[] {
    const count = Math.min(k, n);
    const all = Array.from({ length: n }, (_, i) => i);
    this.shuffle(all);
    return all.slice(0, count);
  }
}

export const seedOf = (...parts: Array<string | number>): string => parts.join("|");

/* ── formatting ───────────────────────────────────────────────────────── */

export function formatBytes(bytes: number): string {
  const sign = bytes < 0 ? "-" : "";
  let value = Math.abs(bytes);
  const units = ["B", "KB", "MB", "GB", "TB", "PB"];
  let unit = 0;
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024;
    unit += 1;
  }
  const digits = value >= 100 || unit === 0 ? 0 : value >= 10 ? 1 : 2;
  return `${sign}${value.toFixed(digits)} ${units[unit]}`;
}

export function formatDuration(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return "—";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  const seconds = ms / 1000;
  if (seconds < 60) return `${seconds.toFixed(1)} s`;
  const minutes = Math.floor(seconds / 60);
  const rest = Math.round(seconds % 60);
  if (minutes < 60) return `${minutes}m ${rest}s`;
  const hours = Math.floor(minutes / 60);
  return `${hours}h ${minutes % 60}m`;
}

/** Parse `2MB`, `512kb`, `1.5GB`, `100000` into bytes. */
export function parseSize(text: string): number {
  const match = /^\s*([0-9]*\.?[0-9]+)\s*(b|kb|mb|gb|tb)?\s*$/i.exec(text);
  if (!match) throw new Error(`invalid size: ${text}`);
  const value = Number(match[1]);
  const unit = (match[2] ?? "b").toLowerCase();
  const scale =
    unit === "tb" ? 1024 ** 4 : unit === "gb" ? 1024 ** 3 : unit === "mb" ? 1024 ** 2 : unit === "kb" ? 1024 : 1;
  return Math.round(value * scale);
}

export const clamp = (value: number, min: number, max: number): number =>
  value < min ? min : value > max ? max : value;

/** Median of a numeric list (does not mutate the input). */
export function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 === 1
    ? (sorted[mid] as number)
    : ((sorted[mid - 1] as number) + (sorted[mid] as number)) / 2;
}

/* ── logging ─────────────────────────────────────────────────────────── */

export type LogLevel = "debug" | "info" | "warn" | "error";

const LEVELS: Record<LogLevel, number> = { debug: 10, info: 20, warn: 30, error: 40 };

export interface LogSink {
  (line: string): void;
}

/**
 * A logger that writes one JSON object per line to stderr and, optionally, to a
 * file. Never to stdout: stdout is reserved for machine-readable output (the
 * dashboard URL, CLI JSON), so an operator can parse it.
 */
export class Logger {
  readonly scope: string;
  level: LogLevel;
  #file: string | null;
  #fileBroken = false;

  constructor(scope: string, level: LogLevel = "info", file: string | null = null) {
    this.scope = scope;
    this.level = level;
    this.#file = file;
  }

  withScope(scope: string): Logger {
    return new Logger(`${this.scope}/${scope}`, this.level, this.#file);
  }

  toFile(file: string): Logger {
    return new Logger(this.scope, this.level, file);
  }

  debug(message: string, fields?: Record<string, unknown>): void {
    this.#write("debug", message, fields);
  }
  info(message: string, fields?: Record<string, unknown>): void {
    this.#write("info", message, fields);
  }
  warn(message: string, fields?: Record<string, unknown>): void {
    this.#write("warn", message, fields);
  }
  error(message: string, fields?: Record<string, unknown>): void {
    this.#write("error", message, fields);
  }

  #write(level: LogLevel, message: string, fields?: Record<string, unknown>): void {
    if (LEVELS[level] < LEVELS[this.level]) return;
    const line = JSON.stringify({
      ts: nowIso(),
      level,
      scope: this.scope,
      msg: message,
      ...(fields ?? {}),
    });
    try {
      process.stderr.write(`${line}\n`);
    } catch {
      /* a closed stderr must never crash training */
    }
    if (this.#file !== null && !this.#fileBroken) {
      try {
        mkdirSync(path.dirname(this.#file));
        fs.appendFileSync(this.#file, `${line}\n`);
      } catch {
        this.#fileBroken = true;
      }
    }
  }
}

export const logger = (scope: string, level: LogLevel = "info"): Logger => new Logger(scope, level);

/** One-shot promise timeout: races `promise` against a timer. */
export async function withTimeout<T>(
  promise: Promise<T>,
  ms: number,
  what = "operation",
): Promise<T> {
  let timer: NodeJS.Timeout | undefined;
  try {
    return await Promise.race([
      promise,
      new Promise<T>((_, reject) => {
        timer = setTimeout(() => reject(new Error(`${what} timed out after ${ms} ms`)), ms);
        timer.unref?.();
      }),
    ]);
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
}
