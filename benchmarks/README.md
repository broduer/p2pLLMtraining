# Benchmarks

`benchmarks/results.json` is produced by the repository's own training loop and sparse codec. It is
committed so the site's figures can be checked against a known run. CI reruns the benchmark with
`--check --compare benchmarks/results.json`: the check validates the wire format and arithmetic, and
the comparison fails if the deterministic fields — parameters, coordinates, bytes, dense traffic or
ratio — differ from the committed result. Throughput and environment are deliberately excluded.

## Run it

```bash
# from the repository root; needs Python and the PyTorch worker's dependencies
bun install
python -m pip install -r packages/pytorch/requirements.txt

bun run bench -- --check          # human-readable, fails on a broken measurement
bun run bench -- --json           # machine-readable to stdout
bun run bench:refresh             # rewrite benchmarks/results.json (only if its checks pass)
```

On Windows the same command is `cd packages/pytorch; python -m alphaai_pytorch.benchmark --check`.
The benchmark takes about ten seconds on a 6-thread CPU for the default 40 steps. After a refresh,
update the site cards and the summary below, then run `bun run check:bench`.

## What is measured

The benchmark builds the `llm-33m` preset, trains it for 40 AdamW inner steps on deterministic
synthetic batches, forms the real DiLoCo pseudogradient `theta_start - theta_local`, and sparsifies
that with the production `sparse-int8-topk-v1` codec at top-k 0.3%. It then decodes the wire blob back
to the model tensors, so a broken frame fails the run.

| metric | meaning |
|---|---|
| `sparseUpdate.bytes` | exact length of the sparse wire blob: `u32 count ‖ u32[count] indices ‖ i8[count] values ‖ f32 scale` per tensor |
| `sparseUpdate.coordinates` | coordinates actually selected by top-k |
| `denseTraffic.bytesPerRound` | `parameters × 4 bytes × 2` (ring all-reduce) `× inner steps` — arithmetic from the measured parameter count, not a network test |
| `compressionRatio` | `denseTraffic.bytesPerRound ÷ sparseUpdate.bytes` |
| `throughput.tokensPerSecond` | tokens processed by the timed inner steps ÷ wall time; includes forward, backward and AdamW |
| `throughput.stepsPerSecond` | timed inner steps ÷ wall time |

The sparse size is deterministic for a given preset, top-k and step count. Throughput depends on the
machine, so the report includes CPU, thread count, Python and PyTorch versions and the measurement
timestamp. Never quote a throughput number without those.

## Current run

`results.json` was measured on 2026-12-04 on Windows 11 (AMD64, 6 PyTorch threads), Python 3.12.10,
PyTorch 2.11.0+cpu:

- **161,187 bytes** for 32,167 coordinates — 0.16 MB per round.
- **3.43 GB** of dense 40-step ring traffic for the same 10,721,664-parameter model.
- **21,285×** less traffic for the measured frame.
- **2,234 tokens/s** (4.36 steps/s at 4 × 128 tokens per step).

These are the numbers on the site; `tools/check-bench.mjs` fails if the displayed cards drift from the
committed JSON. They are not a claim about GPU throughput or a 7B model: no 7B run is measured here.
