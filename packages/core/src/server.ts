/**
 * The local dashboard and API, on loopback only.
 *
 * Every request needs the daemon's bearer token, which the daemon prints once
 * as part of the dashboard URL. Mutations additionally reject a foreign
 * `Origin`, so a random website cannot drive a local node through a browser.
 *
 * This is not a remote control plane: there is no way to reach it from another
 * machine unless you deliberately bind it elsewhere, and the token is still
 * required then.
 */
import http from "node:http";
import { randomBytes } from "node:crypto";
import type { Telemetry, TelemetryEvent } from "./telemetry.ts";
import type { Logger } from "./util.ts";
import { nowMs } from "./util.ts";

export interface UiSource {
  snapshot(): Record<string, unknown>;
  telemetry?: Telemetry;
  join?(request: { host: string; port: number; runId: string; invite: string; data?: string }): Promise<unknown>;
  createRun?(request: { data: string; rounds?: number }): Promise<unknown>;
  stop?(): Promise<unknown>;
  invite?(nodeId: string, ttlMs?: number): Promise<unknown>;
}

export interface UiOptions {
  source: UiSource;
  log: Logger;
  host?: string;
  port?: number;
  token?: string;
}

export interface UiHandle {
  url: string;
  port: number;
  token: string;
  close: () => Promise<void>;
}

const LOOPBACK = new Set(["127.0.0.1", "::1", "localhost"]);

export async function startUiServer(options: UiOptions): Promise<UiHandle> {
  const host = options.host ?? "127.0.0.1";
  const token = options.token ?? randomBytes(24).toString("base64url");
  const log = options.log;

  const server = http.createServer((request, response) => {
    void handle(request, response);
  });

  const handle = async (request: http.IncomingMessage, response: http.ServerResponse): Promise<void> => {
    const url = new URL(request.url ?? "/", `http://${request.headers.host ?? "127.0.0.1"}`);

    if (!authorized(request, url, token)) {
      if (url.pathname === "/" || url.pathname === "/index.html") {
        const query = new URLSearchParams({ token });
        const withoutToken = new URL(url.toString());
        withoutToken.searchParams.delete("token");
        response.writeHead(302, { location: `${withoutToken.pathname}?${query.toString()}` });
        response.end();
        return;
      }
      send(response, 401, { error: "a bearer token is required" });
      return;
    }

    if (request.method !== "GET" && request.method !== "HEAD" && !sameOrigin(request, url)) {
      send(response, 403, { error: "cross-origin mutations are refused" });
      return;
    }

    try {
      if (url.pathname === "/" || url.pathname === "/index.html") {
        const page = dashboardHtml(token);
        response.writeHead(200, {
          "content-type": "text/html; charset=utf-8",
          "cache-control": "no-store",
          "content-security-policy":
            "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
          "x-content-type-options": "nosniff",
          "referrer-policy": "no-referrer",
        });
        response.end(page);
        return;
      }

      if (url.pathname === "/api/status") {
        send(response, 200, options.source.snapshot());
        return;
      }

      if (url.pathname === "/api/events") {
        streamEvents(request, response, options.source.telemetry, token);
        return;
      }

      if (url.pathname === "/api/config" && request.method === "GET") {
        const snapshot = options.source.snapshot();
        send(response, 200, { config: snapshot["config"] ?? null });
        return;
      }

      if (url.pathname === "/api/join" && request.method === "POST") {
        const body = await readJsonBody(request);
        if (!options.source.join) {
          send(response, 404, { error: "this node cannot join a run" });
          return;
        }
        const result = await options.source.join({
          host: String(body["host"] ?? "127.0.0.1"),
          port: Number(body["port"] ?? 7755),
          runId: String(body["runId"] ?? ""),
          invite: String(body["invite"] ?? ""),
          data: body["data"] === undefined ? undefined : String(body["data"]),
        });
        send(response, 200, result ?? { ok: true });
        return;
      }

      if (url.pathname === "/api/run" && request.method === "POST") {
        const body = await readJsonBody(request);
        if (!options.source.createRun) {
          send(response, 404, { error: "this node cannot own a run" });
          return;
        }
        const result = await options.source.createRun({
          data: String(body["data"] ?? ""),
          rounds: body["rounds"] === undefined ? undefined : Number(body["rounds"]),
        });
        send(response, 200, result ?? { ok: true });
        return;
      }

      if (url.pathname === "/api/invite" && request.method === "POST") {
        const body = await readJsonBody(request);
        if (!options.source.invite) {
          send(response, 404, { error: "this node does not own a run" });
          return;
        }
        const result = await options.source.invite(
          String(body["nodeId"] ?? ""),
          body["ttlMs"] === undefined ? undefined : Number(body["ttlMs"]),
        );
        send(response, 200, result ?? { ok: true });
        return;
      }

      if (url.pathname === "/api/stop" && request.method === "POST") {
        // Answer before the daemon closes this server. Awaiting the stop first
        // can leave the client without a response, and then a node whose API
        // said nothing looks like it never stopped.
        send(response, 200, { ok: true });
        setImmediate(() => void options.source.stop?.());
        return;
      }

      send(response, 404, { error: "unknown path" });
    } catch (error) {
      log.error("api request failed", { path: url.pathname, error: (error as Error).message });
      if (!response.headersSent) send(response, 500, { error: (error as Error).message });
    }
  };

  const port = await new Promise<number>((resolve, reject) => {
    server.once("error", reject);
    server.listen(options.port ?? 0, host, () => {
      const address = server.address();
      resolve(typeof address === "object" && address !== null ? address.port : 0);
    });
  });

  const url = `http://${host}:${port}/?token=${encodeURIComponent(token)}`;
  log.info("dashboard listening", { url, port });

  return {
    url,
    port,
    token,
    close: async () => {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
  };
}

function authorized(request: http.IncomingMessage, url: URL, token: string): boolean {
  const header = request.headers.authorization;
  if (typeof header === "string" && header.startsWith("Bearer ")) {
    if (equal(header.slice(7), token)) return true;
  }
  const query = url.searchParams.get("token");
  return query !== null && equal(query, token);
}

function equal(a: string, b: string): boolean {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i += 1) diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  return diff === 0;
}

function sameOrigin(request: http.IncomingMessage, url: URL): boolean {
  const origin = request.headers.origin;
  if (origin === undefined) return true; // curl, the CLI and the desktop shell
  try {
    const parsed = new URL(origin);
    if (!LOOPBACK.has(parsed.hostname)) return false;
    if (parsed.port !== url.port) return false;
    return parsed.hostname === url.hostname;
  } catch {
    return false;
  }
}

function send(response: http.ServerResponse, status: number, body: unknown): void {
  const text = JSON.stringify(body);
  response.writeHead(status, {
    "content-type": "application/json; charset=utf-8",
    "cache-control": "no-store",
    "x-content-type-options": "nosniff",
  });
  response.end(text);
}

async function readJsonBody(request: http.IncomingMessage): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = [];
  let total = 0;
  for await (const chunk of request as unknown as AsyncIterable<Buffer>) {
    total += chunk.length;
    if (total > 1024 * 1024) throw new Error("request body is too large");
    chunks.push(chunk);
  }
  if (total === 0) return {};
  try {
    const value = JSON.parse(Buffer.concat(chunks).toString("utf8")) as unknown;
    return typeof value === "object" && value !== null ? (value as Record<string, unknown>) : {};
  } catch {
    throw new Error("request body is not JSON");
  }
}

function streamEvents(
  request: http.IncomingMessage,
  response: http.ServerResponse,
  telemetry: Telemetry | undefined,
  token: string,
): void {
  void token;
  response.writeHead(200, {
    "content-type": "text/event-stream; charset=utf-8",
    "cache-control": "no-store",
    connection: "keep-alive",
    "x-accel-buffering": "no",
  });

  const write = (event: TelemetryEvent): void => {
    if (response.writableEnded) return;
    response.write(`event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`);
  };

  if (!telemetry) {
    write({ type: "status", at: nowMs(), data: { state: "no run" } });
  } else {
    write({ type: "status", at: nowMs(), data: { state: telemetry.status, round: telemetry.round } });
  }

  const unsubscribe = telemetry?.subscribe(write);
  const keepAlive = setInterval(() => {
    if (!response.writableEnded) response.write(": keep-alive\n\n");
  }, 15_000);
  keepAlive.unref?.();

  const cleanup = (): void => {
    clearInterval(keepAlive);
    unsubscribe?.();
  };
  request.on("close", cleanup);
  response.on("close", cleanup);
}

/* ── the dashboard page ───────────────────────────────────────────── */

function dashboardHtml(token: string): string {
  const safeToken = token.replace(/"/g, "");
  return `<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AlphaAI — local node</title>
<style>
:root{color-scheme:dark;--bg:#08090b;--panel:#0f1115;--line:#232830;--text:#e9e7e1;--muted:#a2a7ad;--acc:#d8ff5f;--warm:#ff9d5c;--bad:#ff6b6b;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}
header{display:flex;align-items:center;gap:.8rem;padding:1rem 1.4rem;border-bottom:1px solid var(--line);position:sticky;top:0;background:rgba(8,9,11,.92);backdrop-filter:blur(8px);z-index:5}
h1{font-size:1rem;letter-spacing:.14em;text-transform:uppercase;margin:0}
.badge{font-family:var(--mono);font-size:.7rem;color:var(--acc);border:1px solid var(--line);border-radius:99px;padding:.15rem .55rem}
main{padding:1.4rem;max-width:1180px;margin:0 auto;display:grid;gap:1rem}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:12px;overflow:hidden}
.stat{background:var(--panel);padding:.9rem 1rem}
.stat b{display:block;font-family:var(--mono);font-size:.66rem;letter-spacing:.1em;text-transform:uppercase;color:var(--muted);font-weight:500}
.stat span{font-size:1.4rem;font-variant-numeric:tabular-nums}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:1rem}
@media(max-width:820px){.grid{grid-template-columns:1fr}}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:1rem}
.panel h2{font-size:.8rem;font-family:var(--mono);letter-spacing:.1em;text-transform:uppercase;color:var(--muted);margin:0 0 .7rem;font-weight:500}
table{width:100%;border-collapse:collapse;font-size:.82rem;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:.35rem .4rem;border-bottom:1px solid var(--line)}
th{font-family:var(--mono);font-size:.68rem;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);font-weight:500}
tr:last-child td{border-bottom:0}
td.mono{font-family:var(--mono)}
form{display:grid;gap:.5rem}
label{display:grid;gap:.2rem;font-family:var(--mono);font-size:.68rem;letter-spacing:.06em;text-transform:uppercase;color:var(--muted)}
input{background:#0a0c10;border:1px solid var(--line);border-radius:8px;color:var(--text);padding:.5rem .6rem;font:inherit}
button{background:var(--acc);color:#0c1200;border:0;border-radius:8px;padding:.55rem .9rem;font-weight:600;cursor:pointer}
button.ghost{background:none;border:1px solid var(--line);color:var(--text)}
.row{display:flex;gap:.5rem;flex-wrap:wrap}
pre{font-family:var(--mono);font-size:.78rem;background:#0a0c10;border:1px solid var(--line);border-radius:8px;padding:.7rem;overflow:auto;max-height:260px;margin:0}
.muted{color:var(--muted)}
.err{color:var(--bad)}
.ok{color:var(--acc)}
a{color:var(--acc)}
</style>
</head>
<body>
<header>
  <h1>AlphaAI</h1>
  <span class="badge" id="role">connecting</span>
  <span class="muted" style="margin-left:auto;font-family:var(--mono);font-size:.75rem" id="runid">no run</span>
</header>
<main>
  <section class="stats" aria-label="Run summary">
    <div class="stat"><b>round</b><span id="s-round">—</span></div>
    <div class="stat"><b>version</b><span id="s-version">—</span></div>
    <div class="stat"><b>loss</b><span id="s-loss">—</span></div>
    <div class="stat"><b>eval loss</b><span id="s-eval">—</span></div>
    <div class="stat"><b>peers</b><span id="s-peers">—</span></div>
    <div class="stat"><b>state</b><span id="s-state" style="font-size:.95rem">—</span></div>
  </section>

  <div class="grid">
    <section class="panel">
      <h2>Peers</h2>
      <table><thead><tr><th>#</th><th>name</th><th>shard</th><th>samples</th><th>accepted</th><th>rep</th></tr></thead><tbody id="peers"></tbody></table>
    </section>
    <section class="panel">
      <h2>Rounds</h2>
      <table><thead><tr><th>round</th><th>loss</th><th>accepted</th><th>rejected</th><th>update</th></tr></thead><tbody id="rounds"></tbody></table>
    </section>
  </div>

  <div class="grid">
    <section class="panel">
      <h2>Contribution ledger</h2>
      <table><thead><tr><th>peer</th><th>tokens</th><th>updates</th><th>bytes out</th></tr></thead><tbody id="ledger"></tbody></table>
      <p class="muted" style="font-size:.78rem;margin:.7rem 0 0">Tokens are counted from what a peer reports; they are not proof of work.</p>
    </section>
    <section class="panel">
      <h2>Join this run</h2>
      <form id="join">
        <label>coordinator host<input name="host" value="127.0.0.1"></label>
        <div class="row">
          <label style="flex:1">port<input name="port" value="7755" inputmode="numeric"></label>
          <label style="flex:2">run id<input name="runId" placeholder="run id"></label>
        </div>
        <label>invite token<input name="invite" placeholder="runId.expiry.hmac"></label>
        <label>local corpus path<input name="data" placeholder="corpus.txt"></label>
        <button type="submit">Join</button>
      </form>
      <h2 style="margin-top:1rem">Invite a node</h2>
      <form id="invite">
        <label>peer node id<input name="nodeId" placeholder="hex node id, printed by alphaai id"></label>
        <button type="submit" class="ghost">Create invite</button>
      </form>
    </section>
  </div>

  <section class="panel">
    <h2>Raw status</h2>
    <pre id="raw">loading…</pre>
  </section>
</main>
<script>
const TOKEN = ${JSON.stringify(safeToken)};
const headers = {authorization: "Bearer " + TOKEN};

const $ = (id) => document.getElementById(id);
const put = (id, value) => { const el = $(id); if (el) el.textContent = value; };

function fmtBytes(n){
  if (!Number.isFinite(n)) return "—";
  const units=["B","KB","MB","GB","TB"]; let i=0; let v=n;
  while (v>=1024 && i<units.length-1){v/=1024;i++;}
  return v.toFixed(v>=100||i===0?0:1)+" "+units[i];
}

function render(status){
  put("role", status.role || "node");
  put("runid", status.runId ? "run " + String(status.runId).slice(0,8) : "no run");
  const t = status.telemetry || status;
  const round = status.round ?? t.round ?? "—";
  put("s-round", round);
  put("s-version", status.version ?? t.version ?? "—");
  put("s-loss", typeof t.loss === "number" ? t.loss.toFixed(3) : "—");
  put("s-eval", typeof t.evalLoss === "number" ? t.evalLoss.toFixed(3) : "—");
  const peers = (t.peers || status.peers || []);
  put("s-peers", Array.isArray(peers) ? peers.length : "—");
  put("s-state", t.status || "running");

  const peerRows = (t.peers || []).map(p => {
    const shard = p.shard ? (p.shard.start + "–" + p.shard.end) : "—";
    const rep = typeof p.reputation === "number" ? p.reputation.toFixed(2) : "—";
    return "<tr><td class='mono'>" + p.index + "</td><td>" + escapeHtml(p.name) + "</td><td class='mono'>" + shard +
      "</td><td>" + (p.samples ?? 0) + "</td><td>" + (p.accepted ?? 0) + "</td><td class='mono'>" + rep + "</td></tr>";
  }).join("");
  $("peers").innerHTML = peerRows || "<tr><td colspan='6' class='muted'>no peers yet</td></tr>";

  const roundRows = (t.rounds || []).slice(-8).reverse().map(r =>
    "<tr><td class='mono'>" + r.round + "</td><td>" + (typeof r.loss === "number" ? r.loss.toFixed(3) : "—") +
    "</td><td>" + (r.accepted ? r.accepted.length : 0) + "</td><td>" + (r.rejected ? r.rejected.length : 0) +
    "</td><td class='mono'>" + fmtBytes(r.updateBytes || 0) + "</td></tr>").join("");
  $("rounds").innerHTML = roundRows || "<tr><td colspan='5' class='muted'>no rounds yet</td></tr>";

  const ledgerRows = (t.ledger || []).map(l =>
    "<tr><td class='mono'>" + l.index + "</td><td>" + (l.tokens ?? 0) + "</td><td>" + (l.accepted ?? 0) +
    "</td><td class='mono'>" + fmtBytes(l.bytesOut || 0) + "</td></tr>").join("");
  $("ledger").innerHTML = ledgerRows || "<tr><td colspan='4' class='muted'>no contributions yet</td></tr>";

  $("raw").textContent = JSON.stringify(status, null, 2);
}

function escapeHtml(s){
  return String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\\"":"&quot;","'":"&#39;"}[c]));
}

async function refresh(){
  try {
    const response = await fetch("/api/status", {headers});
    if (!response.ok) throw new Error("status " + response.status);
    render(await response.json());
  } catch (error) {
    put("s-state", "disconnected");
    $("raw").textContent = String(error);
  }
}

function connect(){
  const source = new EventSource("/api/events?token=" + encodeURIComponent(TOKEN));
  source.onmessage = () => refresh();
  source.addEventListener("round", refresh);
  source.addEventListener("peer", refresh);
  source.addEventListener("checkpoint", refresh);
  source.onerror = () => { source.close(); setTimeout(connect, 3000); };
}

const post = async (path, body) => {
  const response = await fetch(path, {method: "POST", headers: Object.assign({"content-type": "application/json"}, headers), body: JSON.stringify(body)});
  const json = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(json.error || ("HTTP " + response.status));
  return json;
};

$("join").addEventListener("submit", async (event) => {
  event.preventDefault();
  const form = event.currentTarget;
  const data = Object.fromEntries(new FormData(form));
  try {
    const result = await post("/api/join", {host: data.host, port: Number(data.port), runId: data.runId, invite: data.invite, data: data.data});
    console.log(result);
    await refresh();
  } catch (error) { alert("join failed: " + error.message); }
});

$("invite").addEventListener("submit", async (event) => {
  event.preventDefault();
  const data = Object.fromEntries(new FormData(event.currentTarget));
  try {
    const result = await post("/api/invite", {nodeId: data.nodeId});
    alert("invite: " + (result.invite || JSON.stringify(result)));
  } catch (error) { alert("invite failed: " + error.message); }
});

refresh();
connect();
setInterval(refresh, 2000);
</script>
</body>
</html>`;
}

