# alphaai_pytorch — the AlphaAI compute plane

Trains real transformer checkpoints inside a AlphaAI peer-to-peer run. The TypeScript `alphaai` daemon
owns networking, crypto and the round schedule; this package owns tensors and speaks the stdio bridge
from `docs/PYTORCH.md`.

```bash
pip install -r packages/pytorch/requirements.txt
python -m alphaai_pytorch.cli --describe
python -m alphaai_pytorch.selftest
python -m alphaai_pytorch.cli --model llm-124m --data corpus.txt --device auto   # run by the daemon
```

## What is implemented

* **Model** (`model.py`): decoder-only transformer — RMSNorm, RoPE, causal self-attention (SDPA when
  available), SwiGLU, tied embeddings, residual-scaled init, optional LoRA adapters.
* **Canonical hashing** (§7): int8 quantisation with `scale = max(1e-12, maxAbs/127)` and exact ties
  rounded toward zero; `paramsHash` over `name:shape:int8bytes`. The rounding rule must match
  `packages/core/src/params.ts` exactly or peers resync every round.
* **Sparse codec** (§6): per tensor `u32 LE count`, `u32 LE indices`, `int8 values`, `f32 LE scale`,
  thin tensors written in canonical spec order; strictly increasing indices; error feedback held
  locally so dropped coordinates are delayed, not lost.
* **Training** (`trainer.py`): DiLoCo — inner AdamW/SGD, optional accumulation, grad clipping,
  cosine/linear warm-down, deterministic batches seeded from the round seed and peer index,
  pseudogradient `θ_start − θ_local`, eval on the last 10 % of the shard, OOM retry with a smaller
  micro-batch, non-finite guards, checkpoints and fp32 snapshots.
* **Bridge** (`bridge.py`): the daemon's `init`, `round_start`, `apply_delta`, `eval`, `snapshot`,
  `checkpoint`, `ping`, `shutdown`; replies `ready`, `update`, `heartbeat`, `eval_result`,
  `snapshot_data`, `log`, `error`. Logs go to stderr, never stdout.

## Bridge details the daemon side must match

* Byte payloads are base64 in the JSON lines (`payload` for updates and snapshots).
* `snapshot_data` includes `format`, `numel`, `tensors` (name, shape, offset, bytes), `sha256` and a
  local `path` the daemon can read directly; `payload` is also included for models up to 16 MiB, so a
  daemon that only accepts inline payloads still works for small models.
* `update` also carries `baseVersion`, `tensors`, `format`, `paramsHash` and `k`; extra fields are
  safe to ignore. `heartbeat` carries `paramsHash` so the daemon can check drift mid-round.
* `applied` is deliberately not used: after `apply_delta` the worker sends nothing; the daemon learns
  the new hash from the next `update`/`heartbeat`, keeping the message set exactly as documented.
* **Sign convention.** Peers send the pseudogradient `θ_start − θ_local` (the coordinator subtracts it
  to descend). The broadcast delta is the signed outer update `U = θ_new − θ_old = −η·(g + μv)`, and
  the worker **adds** it (`apply_delta`). The daemon must broadcast `U`; broadcasting `η(g + μv)`
  instead and expecting the worker to subtract it would push the model the wrong way.
* Data shards are byte ranges `[start, end)`; the worker aligns them to UTF-8, verifies `data.sha256`
  when pinned, and samples batches seeded from `(seed, round)` so spot-checks are comparable.

## Tests

```bash
python -m alphaai_pytorch.selftest                       # 12 algorithm/codec checks on CPU
python -m pytest packages/pytorch/tests -q               # the same checks as unit tests
PYTHONPATH=. python tools/bridge_e2e.py                   # spawns the worker like the daemon does
```

The end-to-end check drives `init`, `round_start`, `eval`, `apply_delta`, `snapshot`,
`checkpoint`, an unknown message and `shutdown` over stdin/stdout, and parses each sparse blob and
snapshot on the daemon side, including the guarantee that every stdout line is a protocol message.

## Known limits

* Checkpoint/snapshot files are written and read on the same machine; the daemon shards and
  distributes them, this package only produces them.
* The canonical hash and sparse blob must stay byte-identical with `packages/core`; the selftest pins
  the hash/dot/rounding rules, but the TS side must use the same tie rule and tensor order.
* `torch.load` is called with `weights_only=False` because the checkpoint is our own dict; never load
  a checkpoint from an untrusted peer directly.
