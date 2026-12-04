/**
 * Installed-copy smoke test.
 *
 * This drives the control plane that ships inside an installed P2P-AAI, not the
 * repository copy: a coordinator plus two joined peers train a tiny job for a
 * few committed versions, then `run resume` reloads the run from the same
 * installed `resources/core` and prints the restored round and version.
 *
 * Usage: node apps/desktop/test/installed-smoke.mjs "<installed directory>"
 */
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import fsp from "node:fs/promises";
import os from "node:os";
import path from "node:path";

const installRoot = process.argv[2];
if (!installRoot) {
  console.error("usage: node installed-smoke.mjs <installed directory>");
  process.exit(2);
}
const cli = path.join(installRoot, "resources", "core", "src", "cli.ts");
const appExe =
  process.platform === "win32"
    ? path.join(installRoot, "P2P-AAI.exe")
    : path.join(installRoot, "P2P-AAI.app", "Contents", "MacOS", "P2P-AAI");
// The installed app carries its own Node (Electron), so the smoke never needs
// a system `node`; ALPHAAI_NODE is an explicit override for other layouts.
const node = process.env.ALPHAAI_NODE ?? appExe;
const asElectron = node === appExe;
const children = [];
let home = "";

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

const readJson = async (file) => JSON.parse(await fsp.readFile(file, "utf8"));

function start(args, envHome, label) {
  const env = { ...process.env, ALPHAAI_DIR: envHome, ALPHAAI_UI_PORT: "0" };
  if (asElectron) env.ELECTRON_RUN_AS_NODE = "1";
  const child = spawn(node, [cli, ...args], {
    env,
    windowsHide: true,
    stdio: ["ignore", "pipe", "pipe"],
  });
  children.push(child);
  child.stdout.setEncoding("utf8");
  child.stderr.setEncoding("utf8");
  let stdout = "";
  let stderr = "";
  child.stdout.on("data", (chunk) => {
    stdout += chunk;
  });
  child.stderr.on("data", (chunk) => {
    stderr += chunk;
  });
  child.label = label;
  child.output = () => stdout;
  child.errors = () => stderr;
  return child;
}

async function waitFor(predicate, timeoutMs, what) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    let value = null;
    try {
      value = await predicate();
    } catch {
      value = null;
    }
    if (value) return value;
    await sleep(100);
  }
  throw new Error(`timed out waiting for ${what}`);
}

async function waitForPattern(child, pattern, timeoutMs, what) {
  return await waitFor(
    () => {
      const match = child.output().match(pattern);
      return match ?? null;
    },
    timeoutMs,
    what,
  );
}

async function stop(child) {
  if (!child || child.exitCode !== null || child.killed) return;
  child.kill("SIGTERM");
  await waitFor(() => child.exitCode !== null || child.signalCode !== null, 10_000, `${child.label} exit`).catch(
    () => child.kill("SIGKILL"),
  );
}

function parseJson(text) {
  const start = text.indexOf("{");
  const end = text.lastIndexOf("}");
  if (start === -1 || end <= start) throw new Error("no JSON object in CLI output");
  return JSON.parse(text.slice(start, end + 1));
}

async function main() {
  await fsp.access(cli);
  home = await fsp.mkdtemp(path.join(os.tmpdir(), "p2paai-installed-smoke-"));
  const coordinatorHome = path.join(home, "coordinator");
  const corpus = path.join(home, "corpus.txt");
  await fsp.writeFile(
    corpus,
    "alphaai installed copy trains a short run. a peer keeps its data and its momentum local; the coordinator sees one sparse pseudogradient per round.\n",
  );

  const config = [
    "--data",
    corpus,
    "--port",
    "0",
    "--ui-port",
    "0",
    "--inner-steps",
    "1",
    "--batch-size",
    "1",
    "--seq-len",
    "8",
    "--top-k",
    "0.3",
    "--checkpoint-every",
    "1",
    "--eval-every",
    "0",
    "--timeout",
    "10000",
  ];

  console.log(`installed core: ${cli}`);
  const coordinator = start(["run", "create", ...config], coordinatorHome, "coordinator");
  const created = await waitForPattern(
    coordinator,
    /"runId":\s*"([^"]+)"[\s\S]*?"port":\s*(\d+)/,
    120_000,
    "run create output",
  );
  const runId = created[1];
  const port = Number(created[2]);
  const runDir = path.join(coordinatorHome, "runs", runId);
  const stateFile = path.join(runDir, "state.json");
  console.log(`PASS installed run create — run ${runId}, port ${port}`);

  const peerHomes = [path.join(home, "peer-a"), path.join(home, "peer-b")];
  const peerIds = [];
  for (const peerHome of peerHomes) {
    const id = start(["id", "--json"], peerHome, "id");
    const output = await waitForPattern(id, /"nodeId":\s*"([0-9a-f]{64})"/, 60_000, "peer id");
    peerIds.push(output[1]);
    await stop(id);
  }
  assert.notEqual(peerIds[0], peerIds[1], "the two peers must have different identities");

  const invites = [];
  for (const peerId of peerIds) {
    const invite = start(["run", "invite", runId, "--node", peerId, "--json"], coordinatorHome, "invite");
    const output = await waitFor(
      async () => (invite.output().includes("}") ? invite.output() : null),
      60_000,
      "invite output",
    );
    const parsed = parseJson(output);
    invites.push(parsed.invite);
    await stop(invite);
  }
  console.log(`PASS installed invites minted — ${invites.length} peers`);

  const peers = peerHomes.map((peerHome, index) =>
    start(
      [
        "run",
        "join",
        runId,
        "--host",
        "127.0.0.1",
        "--port",
        String(port),
        "--invite",
        invites[index],
        "--data",
        corpus,
      ],
      peerHome,
      `peer-${index + 1}`,
    ),
  );

  const reached = await waitFor(
    async () => {
      const state = await readJson(stateFile);
      return Number(state["version"]) >= 2 ? state : null;
    },
    180_000,
    "two committed versions",
  );
  console.log(`PASS installed peers trained — version ${reached["version"]}, round ${reached["round"]}`);

  for (const child of [...peers, coordinator]) await stop(child);

  // Stopping aborts an open round, so read the committed state after the
  // peers stop: that is the version the installed resume must load.
  const committed = await readJson(stateFile);
  const committedVersion = Number(committed["version"]);
  const committedRound = Number(committed["round"]);
  const checkpointRoot = path.join(runDir, "checkpoints", runId);
  const versions = (await fsp.readdir(checkpointRoot)).filter((name) => /^v\d+$/.test(name)).sort();
  assert.ok(versions.length >= 2, `only ${versions.length} checkpoint version(s)`);
  const latestName = versions[versions.length - 1];
  assert.equal(Number(latestName.slice(1)), committedVersion, "the latest checkpoint is not the state version");
  const latestManifest = await readJson(path.join(checkpointRoot, latestName, "manifest.json"));
  assert.equal(latestManifest["paramsHash"], committed["paramsHash"], "the checkpoint hash differs from the state");
  console.log(`PASS installed checkpoints — ${versions.length} versions, latest ${latestName}`);

  const resumed = start(["run", "resume", runId], coordinatorHome, "resume");
  const resumedOutput = await waitFor(
    async () => {
      const text = resumed.output();
      if (!text.includes("}")) return null;
      const parsed = parseJson(text);
      return parsed["version"] !== undefined ? parsed : null;
    },
    120_000,
    "resume output",
  );
  assert.equal(Number(resumedOutput["version"]), committedVersion, "resume restored another version");
  assert.equal(Number(resumedOutput["round"]), committedRound, "resume restored another round");
  console.log(
    `PASS installed resume — round ${resumedOutput["round"]}, version ${resumedOutput["version"]}`,
  );
  await stop(resumed);

  console.log(
    JSON.stringify(
      {
        installed: installRoot,
        runId,
        port,
        version: resumedOutput["version"],
        round: resumedOutput["round"],
        checkpoints: versions.length,
      },
      null,
      2,
    ),
  );
  console.log("\ninstalled smoke ok");
}

try {
  await main();
} catch (error) {
  for (const child of children) {
    if (child.exitCode === null && !child.killed) child.kill("SIGKILL");
    const stderr = child.errors?.().trim();
    if (stderr) console.error(`${child.label} stderr:\n${stderr.slice(-2000)}`);
  }
  console.error(`FAIL installed smoke — ${error.message}`);
  process.exitCode = 1;
} finally {
  for (const child of children) {
    if (child.exitCode === null && !child.killed) child.kill("SIGKILL");
  }
  if (home) await fsp.rm(home, { recursive: true, force: true }).catch(() => undefined);
}
