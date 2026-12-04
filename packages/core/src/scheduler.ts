/**
 * Resource-awareness: who may train, how hard, and when to pause.
 *
 * This is the difference between a program a volunteer is happy to run in the
 * background and one that takes their GPU at the wrong moment. Everything is a
 * refusal with a reason, so the dashboard can explain itself.
 */
import { execFile } from "node:child_process";
import os from "node:os";
import { promisify } from "node:util";
import type { NodeConfig } from "./config.ts";

const run = promisify(execFile);

export interface HostCaps {
  platform: NodeJS.Platform;
  arch: string;
  cpuCount: number;
  totalMemMB: number;
  freeMemMB: number;
  /** GPU name from nvidia-smi, if there is one. */
  gpu: string | null;
  /** Apple silicon GPU, when on macOS. */
  appleGpu: boolean;
  battery: "unknown" | "charging" | "battery";
}

export interface ScheduleDecision {
  allowed: boolean;
  reason?: string;
  /** Threads the reference trainer may use. */
  threads: number;
  /** Aggregate bandwidth cap in kbit/s (0 = unlimited). */
  bandwidthKbps: number;
}

export async function detectCaps(): Promise<HostCaps> {
  const caps: HostCaps = {
    platform: process.platform,
    arch: process.arch,
    cpuCount: os.availableParallelism?.() ?? os.cpus().length,
    totalMemMB: Math.round(os.totalmem() / (1024 * 1024)),
    freeMemMB: Math.round(os.freemem() / (1024 * 1024)),
    gpu: null,
    appleGpu: process.platform === "darwin" && (process.arch === "arm64" || process.arch === "x64"),
    battery: "unknown",
  };

  try {
    const { stdout } = await run("nvidia-smi", ["--query-gpu=name,memory.total", "--format=csv,noheader"], {
      timeout: 4000,
      windowsHide: true,
    });
    const first = stdout.split(/\r?\n/)[0]?.trim();
    if (first) caps.gpu = first;
  } catch {
    caps.gpu = null;
  }

  caps.battery = await batteryState();
  return caps;
}

async function batteryState(): Promise<HostCaps["battery"]> {
  try {
    if (process.platform === "linux") {
      const { execFile: raw } = await import("node:child_process");
      const status = await new Promise<string>((resolve) => {
        raw("cat", ["/sys/class/power_supply/BAT0/status"], { timeout: 1500 }, (error, stdout) => {
          resolve(error ? "" : stdout.trim());
        });
      });
      if (status === "Charging" || status === "Full") return "charging";
      if (status === "Discharging") return "battery";
      return "unknown";
    }
    if (process.platform === "darwin") {
      const { stdout } = await run("pmset", ["-g", "batt"], { timeout: 1500 });
      if (stdout.includes("AC Power") || stdout.includes("charged")) return "charging";
      if (stdout.includes("Battery Power")) return "battery";
      return "unknown";
    }
    if (process.platform === "win32") {
      const { stdout } = await run(
        "powershell.exe",
        [
          "-NoProfile",
          "-Command",
          "(Get-CimInstance Win32_Battery | Select-Object -First 1).BatteryStatus",
        ],
        { timeout: 4000, windowsHide: true },
      );
      const value = Number(stdout.trim());
      if (value === 2) return "charging";
      if (Number.isFinite(value) && value > 0) return "battery";
      return "unknown";
    }
  } catch {
    return "unknown";
  }
  return "unknown";
}

/**
 * Decide whether this machine trains right now. A user's explicit setting always
 * wins over detection: `pauseOnBattery` pauses, but a machine plugged into the
 * wall keeps working.
 */
export function decideSchedule(caps: HostCaps, config: NodeConfig): ScheduleDecision {
  const threads =
    config.cpuThreads > 0 ? Math.min(config.cpuThreads, caps.cpuCount) : Math.max(1, caps.cpuCount - 1);
  const bandwidthKbps = Math.max(0, config.bandwidthKbps);

  if (config.pauseOnBattery && caps.battery === "battery") {
    return { allowed: false, reason: "on battery", threads, bandwidthKbps };
  }
  if (config.maxMemoryMB > 0 && caps.freeMemMB < config.maxMemoryMB) {
    return {
      allowed: false,
      reason: `free memory ${caps.freeMemMB} MB is below the ${config.maxMemoryMB} MB floor`,
      threads,
      bandwidthKbps,
    };
  }
  return { allowed: true, threads, bandwidthKbps };
}

/**
 * A token bucket shared by all of a node's connections: honest pacing instead of
 * a burst that saturates a volunteer's uplink.
 */
export class BandwidthLimiter {
  readonly bytesPerSecond: number;
  #tokens: number;
  #last: number;
  #waiters: Array<() => void> = [];

  constructor(kbps: number) {
    this.bytesPerSecond = Math.max(0, kbps) * 1024 / 8;
    this.#tokens = this.bytesPerSecond;
    this.#last = Date.now();
  }

  get enabled(): boolean {
    return this.bytesPerSecond > 0;
  }

  /** Wait until `bytes` may be sent. Resolves immediately when unlimited. */
  async take(bytes: number): Promise<void> {
    if (!this.enabled) return;

    const now = Date.now();
    const elapsed = (now - this.#last) / 1000;
    this.#last = now;
    this.#tokens = Math.min(this.bytesPerSecond * 2, this.#tokens + elapsed * this.bytesPerSecond);

    if (this.#tokens >= bytes) {
      this.#tokens -= bytes;
      return;
    }

    const needed = bytes - this.#tokens;
    const waitMs = Math.ceil((needed / this.bytesPerSecond) * 1000);
    this.#tokens = 0;
    await new Promise<void>((resolve) => {
      const timer = setTimeout(resolve, Math.max(5, waitMs));
      timer.unref?.();
      this.#waiters.push(() => {
        clearTimeout(timer);
        resolve();
      });
    });
  }

  /** Stop all pending waits, e.g. when the daemon shuts down. */
  close(): void {
    const waiters = this.#waiters;
    this.#waiters = [];
    for (const wake of waiters) wake();
  }
}
