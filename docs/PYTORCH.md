# PyTorch worker

The compute plane. `alphaai` (TypeScript) owns the network, the crypto and the round schedule; the
Python worker owns tensors. They speak one JSON object per line over the worker's stdin/stdout, on
the same machine only.

```
alphaai run create --data corpus.txt --worker "python -m alphaai_pytorch.cli --model llm-124m"
        │
        └─ spawn ──▶ python worker ──▶ torch (CPU or CUDA)
              ◀── ready / update / applied / eval_result / log
              ──▶ load_params / round_start / apply_delta / eval
```

No network, no ports, no crypto in Python: everything security-relevant stays in one audited place
(`packages/core`), which is why the worker never reimplements the AlphaAI handshake.

## Install

```bash
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r packages/pytorch/requirements.txt
python -m alphaai_pytorch.cli --describe             # resolved model spec as JSON (works without torch)
python -m alphaai_pytorch.selftest                   # tiny model, no downloads
```

CPU-only torch:

```bash
pip install --index-url https://download.pytorch.org/whl/cpu -r packages/pytorch/requirements.txt
```

`alphaai_pytorch.config` and `--describe` import nothing from torch on purpose, so a coordinator can
inspect a worker's spec on a machine without PyTorch installed.

## Model

Decoder-only transformer, pre-norm:

| block | detail |
|---|---|
| embeddings | token embedding, tied with the output head (`--not-tied` disables) |
| norm | RMSNorm, no bias |
| attention | causal self-attention with RoPE (base 10 000) |
| MLP | SwiGLU (`silu(gate) * up`), hidden ≈ 8/3 · d_model |
| output | linear back to vocab, logits shifted to predict the next token |
| adapters | optional LoRA on q/k/v/o and gate/up/down (`--lora rank`) — only adapters are trained |

Presets (`--model`): `llm-33m`, `llm-124m`, `llm-350m`, `llm-1b` (`config.py`). Every preset can be
overridden by `--layers`, `--d-model`, `--heads`, `--vocab`, `--seq-len`.

## Training with DiLoCo

* Inner loop: AdamW (default) or SGD, `innerSteps` steps on batches sampled deterministically from
  the worker's **byte range** of the corpus (`seed`, round, rank — the same `seed` every peer gets in
  `round_start`). Gradient clipping, optional accumulation, OOM retry with a smaller micro-batch.
* Pseudogradient: `Δ = θ_start − θ_local` (the coordinator *subtracts* the robust mean).
* Sparsification: top-|Δ| coordinates to `topK · numel`, int8 with a per-tensor scale, and **error
  feedback**: coordinates dropped this round are added to the next round's pseudogradient.
* The wire layout is §6 of `docs/PROTOCOL.md`, big-endian, and is implemented twice — `sparse.py`
  and `compression.ts` — with `tools/crosscheck.py` proving both produce the same canonical hash
  (`bun run crosscheck`).
* Applying the round: the daemon sends `apply_delta` with the outer step `U = θ_{r+1} − θ_r` and the
  expected hash. The worker computes **`θ_start + U`** (never `θ_local + U`; the local weights are
  only evidence of the pseudogradient) and returns its canonical `paramsHash` as `applied`.
* Checkpoints: `torch.save` of model + optimizer + round + RNG state, written to the run's
  checkpoint directory; the daemon shards, signs and distributes it.

## Bridge protocol (stdio, one JSON object per line)

Every request carries an `id`; every reply echoes it, so a slow round can never be mistaken for
another. Logs go to **stderr**, never stdout.

Daemon → worker:

| `t` | fields | reply |
|---|---|---|
| `load_params` | `version`, `numel`, `tensors:[{name, shape, offset, bytes}]`, `payload` (b64 fp32) | `loaded {paramsHash, version}` |
| `round_start` | `round`, `seed`, `rank`, `shard:{start,end}`, `seqLen`, `innerSteps`, `batchSize`, `lrInner`, `pseudogradient:{topK, format}` | `update {round, payload (b64 sparse blob), k, stats:{loss, tokens, samples, steps, timeMs, checksum}, paramsHash}` |
| `apply_delta` | `version`, `format`, `payload` (b64 sparse blob), `expectHash` | `applied {paramsHash, version}` |
| `eval` | `seed`, `version`, `shard:{start,end}`, `seqLen`, `batchSize`, `maxBatches` | `eval_result {loss, samples, tokens}` |

Worker → daemon, unsolicited:

```json
{"t":"ready","arch":"transformer/…","seed":"…","numel":123551232,"tensors":[…],
 "paramsHash":"…","payload":"<b64 fp32>","device":"cuda:0","dtype":"bf16","model":{…}}
{"t":"heartbeat","round":7,"progress":0.5,"loss":3.5}
{"t":"log","level":"info","message":"…"}
{"t":"error","message":"…","fatal":false}
```

On restart the bridge emits `{"t":"ready","t":"restarted", "pid": …}`-style readiness (see
`bridge.ts`) and the daemon reloads parameters before the next round. `bridge.ts` restarts a crashed
worker with backoff (up to 60 s) and fails any in-flight request with a clear error, so a worker crash
skips a round instead of killing the run.

## Data

The coordinator shards the corpus by byte range. The worker reads `[start, end)` (UTF-8 boundaries
aligned, partial code points dropped), tokenizes byte-level, and batches deterministically: seed the
sampler from `seed` + round + rank, so the swarm's coverage is reproducible and spot-checks compare.
The run pins the corpus SHA-256, so a peer pointing at a different file is refused
(`dataset_mismatch`) instead of training on the wrong data.

## Safety valves

* CUDA OOM: catch `torch.cuda.OutOfMemoryError`, halve the micro-batch, retry once, then report a
  non-fatal `error` so the round is skipped.
* Non-finite loss or gradient: abort the round and report it, rather than admit a NaN into weights.
* Determinism: seed torch, CUDA and numpy per round; keep the pseudogradient computation in fp32.
* A worker peer cannot answer a spot-check replay (its optimizer state is not replayed by the daemon);
  the peer says so (`round_closed`) instead of pretending.

## Presets

| preset | parameters |
|---|---|
| `llm-33m` | 10,721,664 (measured; the name is historical) |
| `llm-124m` | 123.5M (nominal) |
| `llm-350m` | 350M |
| `llm-1b` | 1B |

Run `python -m alphaai_pytorch.cli --describe` for the exact counts of the resolved spec. The preset
names are historical: `llm-33m` trains **10,721,664** parameters, as the benchmark below measures.

## Benchmark

The benchmark trains a preset for 40 AdamW inner steps on deterministic batches, forms the real
DiLoCo pseudogradient, sparsifies it with the production top-k/int8 codec, decodes the wire blob back,
and reports the exact frame size with tokens/s. `--check` fails if the blob does not decode, the frame
is empty, or throughput is not positive; CI runs it on every push.

```bash
bun run bench -- --check
bun run bench:refresh          # rewrite benchmarks/results.json
```

Refreshing rewrites the committed result; then update the site cards and the table below and run
`bun run check:bench` so the displayed numbers and the JSON cannot drift.

Measured 2026-12-04 on Windows 11 (AMD64, 6 PyTorch threads), Python 3.12.10, PyTorch 2.11.0+cpu:

| metric | value |
|---|---|
| trainable parameters | 10,721,664 across 44 tensors |
| top-k | 0.3% → 32,167 coordinates |
| sparse frame | 161,187 bytes (0.161 MB) |
| dense traffic, 40 steps × ring 2× | 3.43 GB |
| compression ratio | 21,285× |
| throughput | 2,234 tokens/s (4.36 steps/s, 4 × 128 tokens/step) |

The sparse size is deterministic for a preset, top-k and step count; throughput depends on the
machine, so every result records the CPU, thread count, Python and Torch versions. The committed
result is `benchmarks/results.json`; `tools/check-bench.mjs` keeps the site's cards in sync with it.
No 7B model is measured here.

## Checks

```bash
python -m alphaai_pytorch.selftest                       # 12 checks, tiny model on CPU
python -m pytest packages/pytorch/tests -q             # if pytest is installed
python packages/pytorch/tools/bridge_e2e.py            # spawns the worker as the daemon does
bun run test:python                                   # AlphaAI's wrapper for the selftest
bun run test:pytest                                   # AlphaAI's wrapper for the pytest suite
bun run test:bridge                                   # AlphaAI's wrapper for the stdio bridge e2e
bun run crosscheck                                    # Python and TypeScript, same params hash
bun run bench -- --check                              # measured sparse update and CPU throughput
```
