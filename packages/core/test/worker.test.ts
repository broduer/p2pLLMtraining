/**
 * A real PyTorch-backed run: one coordinator and two peers, each with its own
 * `python -m alphaai_pytorch.cli` worker over the stdio bridge.
 *
 * This is the slow test. It boots three Python processes, so it runs only with
 * `node --test test/worker.test.ts` (or `bun run test:worker`), not in the fast
 * suite. It asserts the cross-language properties no unit test can: PyTorch's
 * canonical hash equals the coordinator's, and its sparse updates are accepted.
 */
import assert from "node:assert/strict";
import fsp from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";

import { DEFAULT_NODE, DEFAULT_RUN, type Config } from "../src/config.ts";
import { Daemon } from "../src/daemon.ts";
import { loadIdentity } from "../src/crypto.ts";

const QUIET = "warn";

function configFor(workerCommand: string, logLevel: "warn" | "debug" = QUIET): Config {
  return {
    node: {
      ...DEFAULT_NODE,
      bindHost: "127.0.0.1",
      listenPort: 0,
      uiPort: 0,
      pauseOnBattery: false,
      logLevel,
      workerCommand,
    },
    run: {
      ...DEFAULT_RUN,
      innerSteps: 4,
      lrInner: 0.05,
      batchSize: 4,
      seqLen: 16,
      topK: 0.4,
      quorumPct: 1,
      roundTimeoutMs: 30_000,
      checkpointEvery: 2,
      evalEvery: 2,
      verification: { ...DEFAULT_RUN.verification, spotCheckPct: 0, redundantShards: 1 },
    },
  };
}

test(
  "a PyTorch worker reaches the same parameter hash as the coordinator",
  { timeout: 180_000 },
  async (t) => {
    const home = await fsp.mkdtemp(path.join(os.tmpdir(), "alphaai-worker-test-"));
    // Stop every daemon even when an assertion fails; otherwise an orphaned
    // test process keeps restarting Python workers in the background.
    const daemons: Daemon[] = [];
    t.after(async () => {
      for (const daemon of daemons) await daemon.stop().catch(() => undefined);
    });
    const corpus = path.join(home, "corpus.txt");
    await fsp.writeFile(
      corpus,
      "alphaai weaves idle machines into one training run. a peer trains on its own shard.\n".repeat(8),
      "utf8",
    );

    const pythonPath = path.resolve("packages/pytorch");
    process.env["PYTHONPATH"] = pythonPath;
    const dataArg = corpus.split(path.sep).join("/");
    const worker =
      `python -m alphaai_pytorch.cli --model llm-33m --layers 1 --d-model 64 --heads 4 ` +
      `--seq-len 16 --data "${dataArg}"`;

    process.env["ALPHAAI_DIR"] = path.join(home, "coordinator");
    const coordinator = await Daemon.create({ config: configFor(worker) });
    daemons.push(coordinator);
    const run = await coordinator.createRun({ corpusPath: corpus });

    const startPeer = async (name: string): Promise<Daemon> => {
      process.env["ALPHAAI_DIR"] = path.join(home, name);
      const identity = await loadIdentity();
      const daemon = await Daemon.create({ config: configFor(worker) });
      daemons.push(daemon);
      await daemon.join({
        host: "127.0.0.1",
        port: run.port,
        runId: run.runId,
        invite: coordinator.invite(identity.nodeId),
        corpusPath: corpus,
      });
      return daemon;
    };

    const peerA = await startPeer("peer-a");
    const peerB = await startPeer("peer-b");

    // Remember every worker pid, so the stop below proves the whole tree is
    // reaped and not just disconnected from a still-running Python process.
    const workers: Array<{ name: string; pid: number }> = [];
    for (const [name, daemon] of [
      ["coordinator", coordinator],
      ["peer-a", peerA],
      ["peer-b", peerB],
    ] as const) {
      const worker = (daemon.status() as Record<string, unknown>)["worker"] as Record<string, unknown> | null;
      const pid = worker?.["pid"];
      if (typeof pid === "number") workers.push({ name, pid });
    }
    assert.equal(workers.length, 3, "every daemon booted a worker process");

    const deadline = Date.now() + 150_000;
    while (Date.now() < deadline) {
      const status = coordinator.status() as Record<string, unknown>;
      if (Number(status["round"] ?? 0) >= 3) break;
      await new Promise((resolve) => setTimeout(resolve, 500));
    }

    const status = coordinator.status() as Record<string, unknown>;
    const coordinatorHash = String(
      (status["coordinator"] as Record<string, unknown> | null)?.["paramsHash"] ?? "",
    );

    assert.ok(Number(status["round"] ?? 0) >= 3, `the run reached round ${String(status["round"])}`);
    assert.ok(Number(status["version"] ?? 0) >= 2, "at least two outer steps were applied");
    assert.match(coordinatorHash, /^[0-9a-f]{64}$/);

    for (const [name, daemon] of [
      ["peer-a", peerA],
      ["peer-b", peerB],
    ] as const) {
      const peerStatus = (daemon.status() as Record<string, unknown>)["peer"] as Record<
        string,
        unknown
      > | null;
      assert.ok(peerStatus, `${name} has a peer status`);
      assert.equal(peerStatus?.["paramsHash"], coordinatorHash, `${name} diverged from the coordinator`);
      assert.equal(
        peerStatus?.["version"],
        status["version"],
        `${name} is on a different version`,
      );
      assert.equal((peerStatus?.["worker"] as Record<string, unknown>)?.["alive"], true);
    }

    const telemetry = status["telemetry"] as Record<string, unknown> | null;
    const losses = ((telemetry?.["rounds"] as Array<{ loss: number | null }> | undefined) ?? [])
      .map((round) => round.loss)
      .filter((loss): loss is number => typeof loss === "number");
    assert.ok(losses.length >= 2, "the coordinator recorded the workers' losses");
    assert.ok(losses.every((loss) => Number.isFinite(loss)), "every reported loss is finite");

    await peerA.stop();
    await peerB.stop();
    await coordinator.stop();

    // The bridge must reap the whole worker tree; a leftover child is the bug
    // that used to keep Python processes respawning after the test.
    for (const { name, pid } of workers) {
      let running = true;
      const deadline = Date.now() + 15_000;
      while (running && Date.now() < deadline) {
        try {
          process.kill(pid, 0);
          await new Promise((resolve) => setTimeout(resolve, 100));
        } catch {
          running = false;
        }
      }
      assert.equal(running, false, `${name}'s worker ${pid} outlived its daemon`);
    }
  },
);
