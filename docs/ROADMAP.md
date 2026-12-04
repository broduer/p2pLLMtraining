# Roadmap

Everything under **v0.1.0** is implemented in this repository and covered by a test or a
verification command. Everything under **next** is not, and is listed so nobody mistakes it for
shipped work.

## v0.1.0 — implemented

| area | what exists | how it is checked |
|---|---|---|
| Wire protocol | framed handshake, AEAD frames, sequence windows, invite admission, snapshots, round messages | `test/unit.test.ts` (protocol, replay, reflection, framing) |
| Identity & trust | Ed25519 identity, X25519 handshake, trust on first use, pinning, bans | `test/unit.test.ts` |
| Algorithm | DiLoCo inner loop, Nesterov outer step, top-k int8, error feedback | `test/unit.test.ts`, `test/integration.test.ts` |
| Consensus | canonical int8 hash, exact reconstruction, resync | `test/integration.test.ts` (3 peers, one hash) |
| Robust aggregation | cosine outliers, norm z-clamp, sample × reputation weights | `test/unit.test.ts` |
| Reputation | agreement EMA, strikes, bans | `test/unit.test.ts` |
| Spot-checks | deterministic audits, replay, verdicts | `test/unit.test.ts`, `test/integration.test.ts` (audits on) |
| Checkpoints | sharded, content-addressed, signed, peer-hosted, verified load | `test/unit.test.ts`, `test/integration.test.ts` |
| Data sharding | byte ranges, UTF-8 alignment, deterministic batches | `test/unit.test.ts`, `test/integration.test.ts` |
| Dashboard & API | loopback HTTP, bearer token, SSE, ledger, origin checks | `alphaai node start`, manual |
| Resource policy | bandwidth token bucket, memory floor, battery pause | `alphaai doctor` |
| CLI | id, doctor, config, node start, run create/join/resume/list/status/invite | manual + integration through the API |
| PyTorch worker | transformer, LoRA, AdamW, sparse int8, bridge | `python -m alphaai_pytorch.cli --selftest`, `test/worker.test.ts` |
| Cross-language hashing | Python and TypeScript produce the same canonical hash | `tools/crosscheck.py` + `test/crosscheck.ts` |
| Desktop shell | Electron tray, window, settings, autostart, installers | `node --check`, `electron-builder` config, CI workflow |
| Marketing site | static site + Worker, deployed to Freebuff Sites | preview inspection |

## next — not implemented

1. **BPE tokenizer pinned per run.** Today the PyTorch worker uses byte-level tokens
   (`--vocab` is fixed), so a trained tokenizer is not yet part of the manifest.
2. **Peer-to-peer shard fetch for resumes.** A peer hosts checkpoint shards and the coordinator can
   ask a peer for a missing shard, but a *new* coordinator cannot discover a checkpoint from the
   swarm without a local manifest.
3. **WebRTC transport / hole punching.** Peers behind symmetric NAT need a reachable relay today.
4. **Remote checkpoint storage.** An optional S3-compatible or R2 target is not wired.
5. **Hierarchical aggregation.** Aggregation is a single round at the coordinator; a tree of group
   aggregators would help very large swarms.
6. **Signed installers.** macOS notarisation and Windows code signing are configured in the
   workflow but need the publisher's certificates.
7. **Optimizer-state replay for worker spot-checks.** A PyTorch peer cannot replay a round's
   optimizer state, so its audit is skipped (it says so instead of faking it).
8. **Run discovery.** Seed addresses and peer exchange exist in the protocol sketch; only manual
   `--host`/`--port` joins are wired in the CLI today.
9. **Multi-run hosts.** One node owns or joins one run at a time.
10. **Benchmarks.** No throughput or convergence benchmark is claimed. Numbers on the site are
    labelled arithmetic, not measurements.
