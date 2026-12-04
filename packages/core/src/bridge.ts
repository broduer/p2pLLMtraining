/**
 * The local bridge to the Python compute worker.
 *
 * The daemon spawns `python -m alphaai_pytorch.cli ...` with its stdin/stdout
 * pipes and exchanges one JSON object per line. Every request carries an `id`
 * that the worker echoes, so responses cannot be mismatched.
 *
 * No network is involved: this is a parent/child pipe on one machine, which is
 * why PyTorch never has to reimplement the AlphaAI handshake or the crypto.
 */
import { execFile, spawn, type ChildProcess } from "node:child_process";
import type { JsonMessage } from "./protocol.ts";
import { nowMs, sleep, uuid, type Logger } from "./util.ts";

export interface WorkerEvent {
  type: "heartbeat" | "log" | "error" | "ready" | "update" | "eval_result" | "snapshot_data" | "applied" | "checkpoint_ok" | "pong";
  message: JsonMessage;
}

export interface BridgeOptions {
  command: string;
  cwd?: string;
  log: Logger;
  /** Restart the worker (with backoff) when it exits. */
  restart?: boolean;
  onEvent?: (event: WorkerEvent) => void;
}

interface Waiter {
  expects: Set<string>;
  resolve: (message: JsonMessage) => void;
  reject: (error: Error) => void;
  timer: NodeJS.Timeout;
}

export class WorkerBridge {
  #proc: ChildProcess;
  #options: BridgeOptions;
  #buffer = "";
  #waiters = new Map<string, Waiter>();
  #closed = false;
  #restarting = false;
  #startedAt = nowMs();

  private constructor(proc: ChildProcess, options: BridgeOptions) {
    this.#proc = proc;
    this.#options = options;
    this.#wire(proc);
  }

  static spawn(options: BridgeOptions): WorkerBridge {
    const proc = spawn(options.command, {
      cwd: options.cwd,
      shell: true,
      stdio: ["pipe", "pipe", "pipe"],
      windowsHide: true,
      env: { ...process.env, PYTHONUNBUFFERED: "1" },
    });
    return new WorkerBridge(proc, options);
  }

  get alive(): boolean {
    return !this.#closed && this.#proc.exitCode === null && !this.#proc.killed;
  }

  get pid(): number | undefined {
    return this.#proc.pid;
  }

  #wire(proc: ChildProcess): void {
    proc.stdout?.setEncoding("utf8");
    proc.stdout?.on("data", (chunk: string) => this.#onData(chunk));
    // A stop ends stdin; a late write may then emit an error event, and an
    // unhandled one would take the whole daemon down with it.
    proc.stdin?.on("error", (error) => this.#options.log.debug("worker stdin closed", { error: error.message }));
    proc.stderr?.setEncoding("utf8");
    proc.stderr?.on("data", (chunk: string) => {
      for (const line of chunk.split(/\r?\n/)) {
        if (line.trim() !== "") this.#options.log.debug("worker", { line: line.slice(0, 500) });
      }
    });

    proc.on("error", (error) => {
      this.#options.log.error("worker failed to start", { error: error.message });
      this.#failAll(new Error(`worker error: ${error.message}`));
    });
    proc.on("exit", (code, signal) => {
      if (this.#closed) return;
      this.#options.log.warn("worker exited", { code, signal });
      this.#failAll(new Error(`worker exited with ${code ?? signal}`));
      if (this.#options.restart !== false) void this.#restart();
    });
  }

  async #restart(): Promise<void> {
    if (this.#restarting || this.#closed) return;
    this.#restarting = true;
    let delay = 1000;
    while (!this.#closed) {
      await sleep(delay);
      if (this.#closed) break;
      this.#options.log.info("restarting the worker", { delayMs: delay });
      try {
        const proc = spawn(this.#options.command, {
          cwd: this.#options.cwd,
          shell: true,
          stdio: ["pipe", "pipe", "pipe"],
          windowsHide: true,
          env: { ...process.env, PYTHONUNBUFFERED: "1" },
        });
        this.#proc = proc;
        this.#startedAt = nowMs();
        this.#wire(proc);
        this.#options.onEvent?.({ type: "ready", message: { t: "restarted", pid: proc.pid ?? 0 } });
        this.#restarting = false;
        return;
      } catch (error) {
        this.#options.log.error("worker restart failed", { error: (error as Error).message });
        delay = Math.min(delay * 2, 60_000);
      }
    }
    this.#restarting = false;
  }

  #onData(chunk: string): void {
    this.#buffer += chunk;
    let index = this.#buffer.indexOf("\n");
    while (index !== -1) {
      const line = this.#buffer.slice(0, index).trim();
      this.#buffer = this.#buffer.slice(index + 1);
      if (line !== "") this.#onLine(line);
      index = this.#buffer.indexOf("\n");
    }
    if (this.#buffer.length > 256 * 1024 * 1024) {
      this.#options.log.error("worker stdout exceeded the buffer limit");
      this.#buffer = "";
    }
  }

  #onLine(line: string): void {
    let message: JsonMessage;
    try {
      message = JSON.parse(line) as JsonMessage;
    } catch {
      this.#options.log.debug("worker wrote a non-JSON line", { line: line.slice(0, 300) });
      return;
    }
    if (typeof message.t !== "string") return;

    const id = typeof message["id"] === "string" ? (message["id"] as string) : null;
    if (id !== null) {
      const waiter = this.#waiters.get(id);
      if (waiter && waiter.expects.has(message.t)) {
        clearTimeout(waiter.timer);
        this.#waiters.delete(id);
        waiter.resolve(message);
        return;
      }
    }

    const type = message.t as WorkerEvent["type"];
    this.#options.onEvent?.({ type, message });
  }

  #failAll(error: Error): void {
    for (const waiter of this.#waiters.values()) {
      clearTimeout(waiter.timer);
      waiter.reject(error);
    }
    this.#waiters.clear();
  }

  /** Send a request and wait for one of `expects`. */
  request(message: JsonMessage, expects: string[], timeoutMs = 120_000): Promise<JsonMessage> {
    if (!this.alive) return Promise.reject(new Error("worker is not running"));
    const id = uuid();
    const payload = { ...message, id };

    return new Promise<JsonMessage>((resolve, reject) => {
      const timer = setTimeout(() => {
        this.#waiters.delete(id);
        reject(new Error(`worker did not answer ${message.t} within ${timeoutMs} ms`));
      }, timeoutMs);
      timer.unref?.();

      this.#waiters.set(id, { expects: new Set(expects), resolve, reject, timer });
      try {
        this.#proc.stdin?.write(`${JSON.stringify(payload)}\n`);
      } catch (error) {
        clearTimeout(timer);
        this.#waiters.delete(id);
        reject(new Error(`could not write to the worker: ${(error as Error).message}`));
      }
    });
  }

  close(): void {
    this.#closed = true;
    this.#failAll(new Error("worker bridge closed"));
    const proc = this.#proc;
    const stdin = proc.stdin;
    try {
      // Ask the worker to exit on its own terms before the stdin EOF, so it can
      // answer `bye` and reap itself. Skip a stream that some other path has
      // already ended.
      if (proc.exitCode === null && stdin && stdin.writable && !stdin.writableEnded) {
        stdin.write(`${JSON.stringify({ t: "shutdown" })}\n`);
      }
      stdin?.end();
    } catch {
      /* already gone */
    }
    // Deliberately not unref'd: an unref'd timer lets Node exit before the
    // worker is reaped, leaving the Python process behind after a stop. On
    // Windows the direct child is the `cmd.exe` shell wrapper, so a plain
    // kill would orphan `python.exe`; reap the whole tree instead.
    setTimeout(() => {
      if (proc.exitCode !== null) return;
      if (process.platform === "win32" && proc.pid) {
        execFile("taskkill", ["/PID", String(proc.pid), "/T", "/F"], { windowsHide: true }, () => undefined);
        return;
      }
      proc.kill();
    }, 750);
  }

  get uptimeMs(): number {
    return nowMs() - this.#startedAt;
  }
}
