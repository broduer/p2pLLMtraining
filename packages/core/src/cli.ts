#!/usr/bin/env node
/**
 * The `alphaai` command line.
 *
 * Stdout carries machine-readable lines (`alphaai ui listening on …`) so the
 * desktop shell and scripts can parse it; logs go to stderr.
 */
import path from "node:path";
import { loadConfig, configFile, parseBandwidth, parseMemoryMB, validateConfig } from "./config.ts";
import { createInvite, loadIdentity } from "./crypto.ts";
import { Daemon } from "./daemon.ts";
import { CheckpointStore } from "./checkpoint.ts";
import { RunStore, runsDir } from "./store.ts";
import { detectCaps, decideSchedule } from "./scheduler.ts";
import { Logger, readJson, alphaaiHome } from "./util.ts";

const VERSION = "0.1.0";

interface Args {
  positionals: string[];
  flags: Map<string, string>;
  booleans: Set<string>;
}

function parseArgs(argv: string[]): Args {
  const positionals: string[] = [];
  const flags = new Map<string, string>();
  const booleans = new Set<string>();
  const booleanFlags = new Set([
    "json",
    "help",
    "version",
    "force",
    "no-restart",
    "no-battery-pause",
  ]);

  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i] as string;
    if (arg.startsWith("--")) {
      const body = arg.slice(2);
      const eq = body.indexOf("=");
      if (eq !== -1) {
        flags.set(body.slice(0, eq), body.slice(eq + 1));
        continue;
      }
      if (booleanFlags.has(body)) {
        booleans.add(body);
        continue;
      }
      const next = argv[i + 1];
      if (next !== undefined && !next.startsWith("--")) {
        flags.set(body, next);
        i += 1;
      } else {
        booleans.add(body);
      }
      continue;
    }
    positionals.push(arg);
  }
  return { positionals, flags, booleans };
}

const out = (line: string): void => {
  process.stdout.write(`${line}\n`);
};
const err = (line: string): void => {
  process.stderr.write(`${line}\n`);
};

function usage(): void {
  out(`P2P-AAI (AlphaAI) ${VERSION} — peer-to-peer DiLoCo training

Usage:
  alphaai id                                   print this node's id and fingerprint
  alphaai doctor [--json]                      devices, memory, policy and paths
  alphaai config [show|path]                   print the effective config
  alphaai node start [options]                 start the node and its dashboard
  alphaai run create --data <file> [options]   own a new run (this node coordinates)
  alphaai run join <runId> --host H --port P --invite T --data <file>
  alphaai run resume <runId> [--port P]        resume a run from its store
  alphaai run list                             list local runs
  alphaai run status <runId>                   read a run's state without starting it
  alphaai run invite <runId> --node <nodeId>   mint an invite for a peer
  alphaai checkpoint list <runId>              list a run's checkpoints

Options for "run create":
  --inner-steps N     local steps per round            (default 40)
  --top-k F           fraction of coordinates sent     (default 0.02)
  --batch-size N      micro-batch per local step       (default 8)
  --seq-len N         context length                   (default 256)
  --outer-lr F        outer learning rate              (default 0.7)
  --quorum F          fraction of peers required       (default 0.5)
  --timeout MS        round deadline                   (default 90000)
  --checkpoint-every N  checkpoint every N rounds      (default 10)
  --reference-hidden N hidden width of the reference MLP (default 32)
  --reference-embed N  embedding width of the reference  (default 8)
  --eval-every N      evaluate every N rounds          (default 5)
  --port P            coordinator port (0 = any free)   (default 7755)
  --ui-port P         dashboard port (0 = any free)     (default 7756)
  --run-id ID         use a specific run id
  --worker "CMD"      spawn a PyTorch worker, e.g. "python -m alphaai_pytorch.cli --model llm-124m"
  --bandwidth B       cap in kbit/s, e.g. 8Mbit        (default unlimited)

Everything runs locally. AlphaAI has no servers, no accounts and no telemetry.`);
}

async function main(argv: string[]): Promise<number> {
  const args = parseArgs(argv);
  const command = args.positionals[0] ?? "";

  if (command === "" || args.booleans.has("help") || command === "help") {
    usage();
    return 0;
  }
  if (command === "version" || args.booleans.has("version")) {
    out(VERSION);
    return 0;
  }

  if (command === "id") {
    const identity = await loadIdentity();
    const json = args.booleans.has("json");
    if (json) {
      out(JSON.stringify({ nodeId: identity.nodeId, fingerprint: identity.fingerprint(), file: identity.file }, null, 2));
    } else {
      out(identity.nodeId);
      out(`fingerprint ${identity.fingerprint()}`);
      out(`identity    ${identity.file}`);
    }
    return 0;
  }

  if (command === "doctor") {
    const caps = await detectCaps();
    const config = await loadConfig().catch(async (error) => {
      err(`config problem: ${(error as Error).message}`);
      return loadConfig(path.join(alphaaiHome(), "missing.json")).catch(() => null);
    });
    if (!config) return 1;
    const decision = decideSchedule(caps, config.node);
    const report = {
      version: VERSION,
      node: process.version,
      platform: `${caps.platform} ${caps.arch}`,
      cpuCount: caps.cpuCount,
      memoryMB: { total: caps.totalMemMB, free: caps.freeMemMB },
      gpu: caps.gpu,
      appleGpu: caps.appleGpu,
      battery: caps.battery,
      policy: { allowed: decision.allowed, reason: decision.reason, threads: decision.threads, bandwidthKbps: decision.bandwidthKbps },
      paths: { home: alphaaiHome(), runs: runsDir(), config: configFile() },
      worker: config.node.workerCommand || "(reference trainer)",
    };
    if (args.booleans.has("json")) {
      out(JSON.stringify(report, null, 2));
    } else {
      out(`alphaai ${VERSION} on Node ${process.version}`);
      out(`platform     ${report.platform}`);
      out(`cpu          ${caps.cpuCount} threads, ${caps.freeMemMB} MB free of ${caps.totalMemMB} MB`);
      out(`gpu          ${caps.gpu ?? (caps.appleGpu ? "apple gpu (mps)" : "none detected")}`);
      out(`power        ${caps.battery}`);
      out(`policy       ${decision.allowed ? "allowed" : `paused — ${decision.reason}`}`);
      out(`threads      ${decision.threads}`);
      out(`bandwidth    ${decision.bandwidthKbps > 0 ? `${decision.bandwidthKbps} kbit/s` : "unlimited"}`);
      out(`worker       ${report.worker}`);
      out(`home         ${alphaaiHome()}`);
      out(`runs         ${runsDir()}`);
      out(`config       ${configFile()}`);
    }
    return 0;
  }

  if (command === "config") {
    const action = args.positionals[1] ?? "show";
    if (action === "path") {
      out(configFile());
      return 0;
    }
    const config = await loadConfig();
    const errors = validateConfig(config);
    if (errors.length > 0) {
      for (const error of errors) err(`invalid: ${error}`);
      return 1;
    }
    out(JSON.stringify(config, null, 2));
    return 0;
  }

  if (command === "node" && args.positionals[1] === "start") {
    return await startNode(args);
  }

  if (command === "run") {
    const action = args.positionals[1] ?? "";
    switch (action) {
      case "create":
        return await createRun(args);
      case "join":
        return await joinRun(args);
      case "resume":
        return await resumeRun(args);
      case "list":
        return await listRuns(args);
      case "status":
        return await runStatus(args);
      case "invite":
        return await runInvite(args);
      default:
        err(`unknown run command: ${action || "(none)"}`);
        usage();
        return 2;
    }
  }

  if (command === "checkpoint" && args.positionals[1] === "list") {
    const runId = args.positionals[2];
    if (!runId) {
      err("checkpoint list needs a run id");
      return 2;
    }
    const store = new CheckpointStore(path.join(RunStore.dirFor(runId), "checkpoints"));
    const versions = await store.list(runId);
    if (args.booleans.has("json")) out(JSON.stringify({ runId, versions }, null, 2));
    else out(versions.length === 0 ? "no checkpoints" : versions.map((v) => `v${v}`).join("\n"));
    return 0;
  }

  err(`unknown command: ${command}`);
  usage();
  return 2;
}

async function startNode(args: Args): Promise<number> {
  const config = await loadConfig();
  if (args.flags.has("port")) config.node.listenPort = Number(args.flags.get("port"));
  if (args.flags.has("ui-port")) config.node.uiPort = Number(args.flags.get("ui-port"));
  if (args.flags.has("worker")) config.node.workerCommand = String(args.flags.get("worker"));
  if (args.flags.has("name")) config.node.name = String(args.flags.get("name"));
  if (args.flags.has("bandwidth")) config.node.bandwidthKbps = parseBandwidth(String(args.flags.get("bandwidth")));
  if (args.flags.has("max-memory")) config.node.maxMemoryMB = parseMemoryMB(String(args.flags.get("max-memory")));
  if (args.booleans.has("no-battery-pause")) config.node.pauseOnBattery = false;
  if (args.booleans.has("no-restart")) config.node.restartWorker = false;
  if (args.flags.has("log")) {
    const level = String(args.flags.get("log"));
    if (level === "debug" || level === "info" || level === "warn" || level === "error") {
      config.node.logLevel = level;
    }
  }

  const errors = validateConfig(config);
  if (errors.length > 0) {
    for (const error of errors) err(`invalid: ${error}`);
    return 1;
  }

  const daemon = await Daemon.create({ config });
  const ui = await daemon.startUi();
  out(`alphaai node ${daemon.nodeId.slice(0, 12)}`);
  out(`alphaai ui listening on ${ui.url}`);
  err(`node ${daemon.nodeName} is idle; create or join a run from the dashboard`);

  const stop = async (): Promise<void> => {
    err("stopping");
    await daemon.stop();
    process.exit(0);
  };
  process.once("SIGINT", () => void stop());
  process.once("SIGTERM", () => void stop());
  await new Promise<void>(() => undefined);
  return 0;
}

function runOverrides(args: Args): Record<string, unknown> {
  const over: Record<string, unknown> = {};
  const number = (flag: string): number | undefined => {
    const value = args.flags.get(flag);
    if (value === undefined) return undefined;
    const parsed = Number(value);
    if (!Number.isFinite(parsed)) throw new Error(`--${flag} must be a number`);
    return parsed;
  };
  const map: Array<[string, string]> = [
    ["inner-steps", "innerSteps"],
    ["top-k", "topK"],
    ["batch-size", "batchSize"],
    ["seq-len", "seqLen"],
    ["outer-lr", "outerLr"],
    ["outer-momentum", "outerMomentum"],
    ["quorum", "quorumPct"],
    ["timeout", "roundTimeoutMs"],
    ["checkpoint-every", "checkpointEvery"],
    ["eval-every", "evalEvery"],
    ["staleness", "staleness"],
  ];
  for (const [flag, key] of map) {
    const value = number(flag);
    if (value !== undefined) over[key] = value;
  }

  const reference: Record<string, number> = {};
  const hidden = number("reference-hidden");
  if (hidden !== undefined) reference["hidden"] = hidden;
  const embed = number("reference-embed");
  if (embed !== undefined) reference["embed"] = embed;
  if (Object.keys(reference).length > 0) over["reference"] = reference;
  return over;
}

async function createRun(args: Args): Promise<number> {
  const data = args.flags.get("data");
  if (!data) {
    err("run create needs --data <corpus file>");
    return 2;
  }

  const config = await loadConfig();
  if (args.flags.has("port")) config.node.listenPort = Number(args.flags.get("port"));
  if (args.flags.has("ui-port")) config.node.uiPort = Number(args.flags.get("ui-port"));
  if (args.flags.has("worker")) config.node.workerCommand = String(args.flags.get("worker"));
  if (args.booleans.has("no-battery-pause")) config.node.pauseOnBattery = false;

  const overrides = runOverrides(args);
  const daemon = await Daemon.create({ config });
  const run = await daemon.createRun({
    corpusPath: data,
    runId: args.flags.get("run-id"),
    config: overrides,
    port: args.flags.has("port") ? Number(args.flags.get("port")) : undefined,
    uiPort: args.flags.has("ui-port") ? Number(args.flags.get("ui-port")) : undefined,
  });

  out(`alphaai run listening on 127.0.0.1:${run.port}`);
  if (run.uiUrl) out(`alphaai ui listening on ${run.uiUrl}`);
  out(JSON.stringify({ runId: run.runId, port: run.port, paramsHash: run.paramsHash, specHash: run.specHash }, null, 2));
  err(`run ${run.runId} owns the coordinator; press Ctrl+C to stop`);
  err(`invites: alphaai run invite ${run.runId} --node <peer node id>`);

  const stop = async (): Promise<void> => {
    err("stopping the run");
    await daemon.stop();
    process.exit(0);
  };
  process.once("SIGINT", () => void stop());
  process.once("SIGTERM", () => void stop());
  await new Promise<void>(() => undefined);
  return 0;
}

async function joinRun(args: Args): Promise<number> {
  const runId = args.positionals[2];
  const data = args.flags.get("data");
  const host = args.flags.get("host") ?? "127.0.0.1";
  const port = Number(args.flags.get("port") ?? 7755);
  const invite = args.flags.get("invite");

  if (!runId || !data || !invite) {
    err("run join needs the run id, --data <corpus file> and --invite <token>");
    return 2;
  }

  const config = await loadConfig();
  if (args.flags.has("worker")) config.node.workerCommand = String(args.flags.get("worker"));
  if (args.flags.has("bandwidth")) config.node.bandwidthKbps = parseBandwidth(String(args.flags.get("bandwidth")));
  if (args.booleans.has("no-battery-pause")) config.node.pauseOnBattery = false;

  const daemon = await Daemon.create({ config });
  const result = await daemon.join({ host, port, runId, invite, corpusPath: data });

  if (result.uiUrl) out(`alphaai ui listening on ${result.uiUrl}`);
  out(JSON.stringify(result, null, 2));
  err(`joined run ${runId} as peer ${result.peerIndex}; press Ctrl+C to leave`);

  const stop = async (): Promise<void> => {
    err("leaving the run");
    await daemon.stop();
    process.exit(0);
  };
  process.once("SIGINT", () => void stop());
  process.once("SIGTERM", () => void stop());
  await new Promise<void>(() => undefined);
  return 0;
}

async function resumeRun(args: Args): Promise<number> {
  const runId = args.positionals[2];
  if (!runId) {
    err("run resume needs a run id");
    return 2;
  }
  const config = await loadConfig();
  if (args.flags.has("port")) config.node.listenPort = Number(args.flags.get("port"));
  const daemon = await Daemon.create({ config });
  const result = await daemon.resume(runId);
  if (daemon.uiUrl) out(`alphaai ui listening on ${daemon.uiUrl}`);
  out(JSON.stringify({ runId, ...result }, null, 2));
  const stop = async (): Promise<void> => {
    await daemon.stop();
    process.exit(0);
  };
  process.once("SIGINT", () => void stop());
  process.once("SIGTERM", () => void stop());
  await new Promise<void>(() => undefined);
  return 0;
}

async function listRuns(args: Args): Promise<number> {
  const fs = await import("node:fs/promises");
  const entries = await fs.readdir(runsDir()).catch(() => [] as string[]);
  const runs: Array<Record<string, unknown>> = [];
  for (const entry of entries) {
    const state = await readJson<Record<string, unknown> | undefined>(
      path.join(runsDir(), entry, "state.json"),
      undefined,
    ).catch(() => undefined);
    if (state) {
      runs.push({
        runId: state["runId"],
        status: state["status"],
        round: state["round"],
        version: state["version"],
        peers: Array.isArray(state["peers"]) ? (state["peers"] as unknown[]).length : 0,
        createdAt: state["createdAt"],
      });
    }
  }
  if (args.booleans.has("json")) out(JSON.stringify(runs, null, 2));
  else if (runs.length === 0) out("no local runs");
  else {
    for (const run of runs) {
      out(`${run["runId"]}  round ${run["round"]}  v${run["version"]}  ${run["peers"]} peers  ${run["status"]}`);
    }
  }
  return 0;
}

async function runStatus(args: Args): Promise<number> {
  const runId = args.positionals[2];
  if (!runId) {
    err("run status needs a run id");
    return 2;
  }
  const state = await readJson<Record<string, unknown> | undefined>(
    path.join(RunStore.dirFor(runId), "state.json"),
    undefined,
  ).catch(() => undefined);
  if (!state) {
    err(`no local state for run ${runId}`);
    return 1;
  }
  out(JSON.stringify(state, null, 2));
  return 0;
}

async function runInvite(args: Args): Promise<number> {
  const runId = args.positionals[2];
  const nodeId = args.flags.get("node");
  if (!runId || !nodeId) {
    err("run invite needs the run id and --node <peer node id from `alphaai id`>");
    return 2;
  }
  if (!/^[0-9a-f]{64}$/.test(nodeId)) {
    err("a node id is 64 hex characters");
    return 2;
  }
  const store = await RunStore.open(RunStore.dirFor(runId));
  const ttl = args.flags.has("ttl") ? Number(args.flags.get("ttl")) : undefined;
  const invite = createInvite(store.secret, store.runId, nodeId, ttl);
  if (args.booleans.has("json")) out(JSON.stringify({ runId, nodeId, invite }, null, 2));
  else out(invite);
  return 0;
}

const logger = new Logger("alphaai", "info");

main(process.argv.slice(2))
  .then((code) => {
    if (code !== 0) process.exitCode = code;
  })
  .catch((error: unknown) => {
    logger.error("command failed", { error: (error as Error).message });
    err(`error: ${(error as Error).message}`);
    process.exitCode = 1;
  });

