# Architecture

## Planes

```
┌───────────────────────────── packages/pytorch (compute plane) ──────────────────────────────┐
│  real transformer, AdamW inner steps, LoRA, pseudogradient, top-k int8 sparsification       │
└───────────────────────────────────▲─────────────────────────────────────────────────────────┘
                                    │  one JSON object per line over stdio (local only)
┌───────────────────────────── packages/core (control plane) ─────────────────────────────────┐
│  identity · handshake · AEAD frames · discovery · coordinator · peer · checkpoints · HTTP   │
└───────────────────────────────────▲─────────────────────────────────────────────────────────┘
                                    │  TCP + AlphaAI handshake, one node per machine
                          ┌─────────┴──────────────────────────────────────────┐
                apps/desktop (Electron shell, tray, autostart, installers)
```

**Why the split.** Networking is a security problem: handshakes, pinned keys, replay windows, DoS
limits. Tensors are a numerical problem. Keeping them apart means one audited implementation of each,
and a volunteer's GPU can crash without taking the swarm down: the daemon restarts the worker with
backoff and skips the round.

## Components (`packages/core/src`)

| file | responsibility |
|---|---|
| `index.ts` | the public API (`Daemon`, config, protocol, crypto, params exports) |
| `index-internal.ts` | internal re-exports used by the coordinator/peer modules |
| `config.ts` | `Config = {node, run}`, defaults, merging, env overrides, validation |
| `util.ts` | atomic files, hashing, encodings, seeded `Rng`, formatting, JSON-lines `Logger` |
| `crypto.ts` | identity (Ed25519 + X25519), `nodeId`, session keys, invite tokens, PoW, trust store |
| `protocol.ts` | frame codec, `SecureChannel` (AEAD, sequence windows), handshake transcript |
| `net.ts` | listeners, outbound connect, handshake driver, connection lifecycle, limiter |
| `params.ts` | params containers, canonical int8 hash, quantized/floating snapshots, vector ops |
| `compression.ts` | top-k selection, int8 quantization, error feedback, sparse codec |
| `dataset.ts` | corpus loading, byte-range shards, UTF-8 alignment, deterministic sampler |
| `reference-model.ts` | char-level MLP LM with manual backward (executable spec for the trainer) |
| `trainer.ts` | inner loop (AdamW/SGD), pseudogradient, sparsify, replay for spot-checks |
| `aggregation.ts` | robust sample-weighted mean, cosine outliers, norm z-clamp, renormalisation |
| `verification.ts` | audit seed, deterministic spot-check choice, verdict (checksum or cosine) |
| `reputation.ts` | agreement EMA, strikes, `BAN_STRIKES = 3`, persistence |
| `checkpoint.ts` | sharded content-addressed checkpoints, signed manifests, verify, resume |
| `scheduler.ts` | bandwidth, CPU/memory caps, idle-only, battery pause |
| `telemetry.ts` | metrics, round history, contribution ledger, event fan-out |
| `run-types.ts` | persisted run/peer state shapes |
| `store.ts` | crash-safe state: `~/.alphaai/runs/…` and `~/.alphaai/peers/…` |
| `daemon.ts` | one process: identity, trust, optional worker, run ownership or membership |
| `daemon-model.ts` | parameter containers and losses shared by daemon paths |
| `coordinator.ts` | run owner: admission, shards, rounds, aggregation, consensus, checkpoints |
| `peer.ts` | member: join, snapshot, rounds, apply, heartbeats, resync, hosting shards |
| `bridge.ts` | Python worker bridge: spawn, JSON framing, request ids, restart |
| `server.ts` | loopback dashboard + API, bearer token, SSE, origin checks |
| `cli.ts` | `id`, `doctor`, `config`, `node start`, `run create/join/resume/list/status/invite`, `checkpoint list` |

## Data model

```ts
type TensorData = { name: string; shape: number[]; data: Float32Array };
type Params = TensorData[];                 // canonical order = spec order
type ModelSpec = { arch: string; tensors: {name, shape}[]; numel: number };

type RunConfig = {
  innerSteps: number; lrInner: number; innerDecay: number;
  batchSize: number; seqLen: number;
  innerOptimizer: "adamw" | "sgd"; beta1; beta2; eps; weightDecay; gradClip;
  outerLr: number; outerMomentum: number;
  topK: number;            // fraction of coordinates sent
  staleness: number;       // rounds a peer may lag
  quorumPct: number;       // fraction required before an outer step
  roundTimeoutMs: number;
  checkpointEvery: number; evalEvery: number;
  maxUpdateBytes: number;
  verification: { spotCheckPct; cosineThreshold; maxAbsMultiplier; normZClamp; redundantShards; powBits };
};

type NodeConfig = {
  name; bindHost; listenPort; uiPort; maxConns; maxConnsPerIp;
  handshakeTimeoutMs; heartbeatIntervalMs; bandwidthKbps;
  workerCommand; restartWorker; pauseOnBattery; onlyIdle;
  cpuThreads; maxMemoryMB; logLevel; seeds; powBits;
};
```

## State on disk

```
~/.alphaai/identity.json                 Ed25519 + X25519 keys, nodeId (0600)
~/.alphaai/trust.json                    TOFU trust store, bans, strikes
~/.alphaai/config.json                   effective config
~/.alphaai/runs/<runId>/state.json       run state: spec, config, round, version, peers
~/.alphaai/runs/<runId>/secret           run secret, 32 raw bytes, HMAC key for invites (0600)
~/.alphaai/runs/<runId>/params.json|.bin  coordinator's fp32 parameters (lossless)
~/.alphaai/runs/<runId>/velocity.json|.bin outer Nesterov momentum, for resume
~/.alphaai/runs/<runId>/reputation.json  per-run agreement, strikes, bans
~/.alphaai/runs/<runId>/run.log          JSON-lines log
~/.alphaai/runs/<runId>/checkpoints/     sharded, signed checkpoints
~/.alphaai/peers/<runId>/                a peer's local copy, so a restart resumes
```

Every write is atomic (temp file + rename), so a crash mid-write leaves the previous state intact.
`alphaai run resume <runId>` reloads parameters and momentum and continues the schedule.

## Coordinator state machine

```
  idle ──join──▶ admitting ──quorum──▶ running ──round deadline──▶ aggregating ──▶ running
                    │                                             │
                    └── all rejected ─▶ failed                    └── checkpoint due ─▶ saving
```

Rounds are serialised: there is never more than one open round, so a peer never sees two
`paramsVersion`s live. Peers are asynchronous within a round: they train on their own shard and their
`update` must arrive before the deadline.

## Failure handling

* **Peer crash**: TCP close marks the slot `left`; shards are reassigned; the peer reconnects with
  backoff and resyncs if its hash drifted.
* **Coordinator crash**: peers retry with backoff; `alphaai run resume` recreates the coordinator from
  `state.json`, parameters, momentum and the latest checkpoint.
* **Divergent peer**: an applied step whose `paramsHash` differs from the coordinator's triggers
  `resync`; a poisoned or malformed delta earns a strike in `reputation.ts`.
* **Slow link**: the update is skipped this round; `staleness` bounds how long the peer may lag.
* **Worker crash**: `bridge.ts` restarts it with backoff; the round is skipped, not failed.
