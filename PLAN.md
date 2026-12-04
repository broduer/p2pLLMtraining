# P2P-AAI (AlphaAI) — build plan

**P2P-AAI (AlphaAI)** weaves idle machines into one training run. It is a peer-to-peer system for training and
fine-tuning LLMs (and other large models) across Windows, macOS and Linux boxes that their owners
don't fully use — desktops, gaming rigs, laptops and home servers — while keeping the network
honest enough that a stranger's GPU cannot silently poison your model.

Tagline: *Weave idle compute into one training run.*

---

## 1. Problem

Training and fine-tuning an LLM needs far more aggregate compute than any single volunteer machine
has. Existing volunteer-compute systems (BOINC, Folding@home) are built for embarrassingly parallel
work with tiny per-unit state. Modern LLM training is the opposite: one huge parameter vector that
every step touches, plus gradients that are large, dense and easy to corrupt.

The two things that make a naive design fail:

1. **Bandwidth.** Full-gradient all-reduce of a 7B model is ~28 GB per step in fp32. That cannot run
   over home upload links, so the algorithm must not communicate every step.
2. **Trust.** Peers are anonymous volunteers. Poisoned gradients, Sybil swarms, replayed messages,
   free-riders and crash-on-desync attacks all have to be handled by the protocol, not by hope.

## 2. Approach

AlphaAI implements **DiLoCo** (Distributed Low-Communication training):

```
                 ┌──────────── coordinator (one node owns the run) ────────────┐
 round r:        │  θ_r  ──round_start──▶  peers                              │
 peers:          │        θ_r − H·∇L for H local steps  →  Δ_r = θ_r − θ_local │
                 │  ◀── update (sparse, int8, top-k)                           │
 coordinator:    │  robust average Δ̄_r → Nesterov outer step → θ_{r+1}          │
                 │  ──round_result (broadcast the accepted delta)──▶           │
                 └────────────────────────────────────────────────────────────┘
```

* Peers do **H inner optimizer steps** (AdamW by default) on their own data shard. Only one
  pseudogradient exchange happens per outer round, so communication drops by ~2–3 orders of
  magnitude versus data-parallel training.
* The pseudogradient is **top-k sparsified and int8 quantized** at the peer, with **error feedback**
  so dropped coordinates are not lost, only delayed. A 7B model's acceptable update is tens of MB per
  round instead of 28 GB per step.
* The coordinator runs a **Nesterov-momentum outer optimizer** on the robustly averaged
  pseudogradient and broadcasts the accepted sparse delta. Peers apply it to their local copy, so
  their weights converge without ever shipping full parameters except at join/resync time.
* Parameters are addressed by a **canonical int8 quantized hash**, so every peer can prove it holds
  the same weights the coordinator holds, and a mismatch triggers a resync instead of silent
  divergence.
* Membership is **elastic**: join and leave between rounds, stale peers skipped with weight
  renormalisation, quorum checked before applying an update.

Everything above is domain logic; it sits on a small, strict networking substrate:

* **Identity**: Ed25519 signing key + X25519 agreement key per node, generated locally. `nodeId` is
  the SHA-256 of the signing key. No accounts, no central authority.
* **Transport**: direct TCP with an application-level handshake — ephemeral X25519 (forward secrecy),
  HKDF-SHA256 session keys, separate c2s/s2c keys, AES-256-GCM frames with sequence numbers, and
  Ed25519 signatures over the handshake transcript (mutual authentication without a CA or TLS
  certificates).
* **Trust on first use** plus per-run pinning: a run manifest pins the peer set and model spec, so a
  peer that has been seen once cannot be impersonated later in that run.
* **Admission**: every join carries an invite token (HMAC over run id + node id) and the run id, and
  the coordinator refuses unknown peers, expired tokens and replayed handshakes.
* **Discovery**: seed addresses, a peer-exchange message so the swarm grows itself, and a relay
  fallback for peers that cannot accept inbound connections.

### Ranked feature set (all implemented)

| # | Feature | Where |
|---|---------|-------|
| 1 | DiLoCo with inner AdamW/SGD and Nesterov outer optimizer | `trainer.ts`, `coordinator.ts` |
| 2 | Top-k sparsification + int8 quantization + error feedback | `compression.ts` |
| 3 | Canonical int8 parameter hashing & consensus check | `params.ts` |
| 4 | Mutual-auth handshake, AEAD frames, replay protection | `crypto.ts`, `protocol.ts` |
| 5 | Invite tokens, pinned peer sets, model-spec pinning | `crypto.ts`, `coordinator.ts` |
| 6 | Elastic membership, grace rounds, quorum, staleness | `coordinator.ts` |
| 7 | Robust aggregation (weighted median-of-cosines + norm z-score) | `aggregation.ts` |
| 8 | Reputation: agreement EMA, strike/ban logic | `reputation.ts` |
| 9 | Spot-check recomputation challenge | `verification.ts` |
| 10 | Sharded, content-addressed, signed checkpoints + resume | `checkpoint.ts` |
| 11 | Deterministic data sharding by byte range + seeded sampling | `dataset.ts` |
| 12 | PyTorch worker bridge (real transformer training on GPU) | `packages/pytorch` |
| 13 | Local HTTP API + dashboard with SSE live telemetry | `server.ts` |
| 14 | Bandwidth limiter, CPU/memory caps, idle-only and battery pause | `scheduler.ts` |
| 15 | Contribution ledger (tokens, rounds, proofs) | `telemetry.ts` |
| 16 | Cross-platform desktop app and installers | `apps/desktop` |
| 17 | Marketing site served on Freebuff Sites | `apps/site` |
| 18 | Crash-safe run state, atomic writes, reconnect with backoff | `store.ts`, `net.ts` |

## 3. Repository layout

```
packages/core      TypeScript control plane: protocol, coordinator, peer, CLI, dashboard, tests
packages/pytorch   Python compute plane: real PyTorch DiLoCo worker, spoken over a local bridge
apps/desktop       Electron shell + electron-builder targets (win nsis, mac dmg, linux AppImage/deb)
apps/site          Marketing site (static assets + Worker, deployable to Freebuff Sites)
docs/              ARCHITECTURE, PROTOCOL, SECURITY, OPERATIONS, PYTORCH, ROADMAP
```

The split follows one rule: **networking and trust live in TypeScript, tensors live in Python.**
The Python worker speaks one JSON object per line over stdio to a local `alphaai` daemon, so there is
exactly one implementation of the wire protocol and the crypto, and PyTorch code never has to
reimplement a handshake.

## 4. Model coverage

* **Reference model in TypeScript** (char-level MLP language model): small enough to train in a unit
  test on CPU, real enough that loss decreases and convergence can be asserted. This is the
  executable specification for the training algorithm, and what the integration test drives across
  three peers.
* **PyTorch worker** (decoder-only transformer: RMSNorm, RoPE, SwiGLU, tied embeddings, optional
  LoRA adapters): the production path. It plugs into the same rounds and speaks the same sparse
  update format.

## 5. Trust model in one paragraph

The coordinator is trusted for correctness of aggregation, not for access to your data or weights;
each run pins the model spec hash and dataset hashes, so a run cannot be swapped underneath peers.
Peers are untrusted: their updates are compressed, bounded in size, checked for shape/round/base
version, scored by cosine agreement to a robust median and by norm outliers, strike-accumulated and
banned, and randomly spot-checked by asking two peers to recompute a fixed batch and comparing
their gradients. Sybil resistance comes from invite tokens, per-run pinning and reputation rather
than proof-of-work, which is available as an optional admission cost.

## 6. Delivery

1. `docs/` — architecture and the frozen wire protocol.
2. `packages/core` — crypto, protocol, coordinator, peer, checkpointing, dashboard, CLI, tests.
3. `packages/pytorch` — the real training worker.
4. `apps/desktop` — desktop shell + installers for the three platforms.
5. `apps/site` — site, deployed to Freebuff Sites preview.
6. `README.md` + `docs/OPERATIONS.md` — how an operator runs a run.

Checks: `bun run typecheck` for the control plane, `bun run test:all` for protocol/algorithm/
integration including the three-peer run and the PyTorch peer, `bun run test:python` for the worker
selftest, `bun run crosscheck` for wire-format agreement between TypeScript and Python, the site
served and published by its Worker, and `alphaai doctor` for platform capability detection. Anything
that could not be run on this machine (e.g. packaging or signing for macOS and Linux installers, or
launching the Electron window) is reported as a limitation, not claimed as done.
