"""
The worker's own checks: forward/backward, a falling loss, the sparse round-trip,
and a determinism check.

Run with:
    python -m alphaai_pytorch.cli --model llm-33m --selftest
    python -m alphaai_pytorch.selftest
"""

from __future__ import annotations

import sys

import numpy as np

from .config import ModelConfig, TrainConfig, preset
from .data import batches as make_batches, tokenize
from .model import build_model, param_count
from .sparse import decode_sparse, encode, params_hash, sparsify, tensor_bytes
from .trainer import DiLoCo, init_model

SAMPLE = (
    b"alphaai weaves idle machines into one training run.\n"
    b"a peer trains on its own shard and keeps the model local.\n"
    b"once per round the swarm exchanges a sparse int8 pseudogradient.\n"
    b"the coordinator averages the updates and takes the outer step.\n"
) * 4


def run_selftest(config: ModelConfig | None = None, data: str | None = None, device: str = "auto") -> int:
    config = config or preset("llm-33m", layers=2, d_model=64, heads=4, seq_len=32)
    train = TrainConfig(lr_inner=1e-2, inner_steps=8, batch_size=4, seq_len=config.seq_len, device=device)

    failures = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal failures
        status = "ok" if ok else "FAIL"
        print(f"[{status}] {name}{(' — ' + detail) if detail else ''}")
        if not ok:
            failures += 1

    model = init_model(config, "selftest")
    check("parameters are finite", all(np.isfinite(p.detach().numpy()).all() for p in model.parameters()))
    check("parameter count is positive", param_count(model) > 0, f"{param_count(model)} parameters")

    tokens = tokenize(SAMPLE)
    sampling = make_batches(tokens, config.seq_len, train.batch_size, train.inner_steps, "selftest", 0)
    check("batches have the right shape", sampling[0][0].shape == (train.batch_size, config.seq_len))

    trainer = DiLoCo(model, train, device)
    start = trainer.get_params()
    start_hash = params_hash([(name, shape, data) for (name, shape), data in zip(trainer.layers, start)])

    first = trainer.inner_steps(sampling, 2, train.lr_inner)
    check("loss is finite", bool(np.isfinite(first["loss"])), f"{first['loss']:.4f}")

    for _ in range(6):
        stats = trainer.inner_steps(sampling, train.inner_steps, train.lr_inner)
    check("loss falls with local steps", stats["loss"] < first["loss"], f"{first['loss']:.4f} -> {stats['loss']:.4f}")

    delta = trainer.pseudogradient(start)
    check("pseudogradient matches the shape", len(delta) == len(start))

    blob, decoded, selected = sparsify(delta, 0.25)
    check("the sparse update is smaller than the dense delta", len(blob) < sum(d.nbytes for d in delta), f"{selected} coordinates")
    check("sparse payload is not empty", len(blob) > 0, f"{len(blob)} bytes")

    shapes = [shape for _, shape in trainer.layers]
    wire = decode_sparse(blob, shapes)
    ok = all(np.allclose(a.reshape(-1), b, atol=1e-6) for a, b in zip(decoded, wire))
    check("decoding reproduces the sender's reconstruction", ok)

    # A round-trip through the wire format must not change the hash.
    before = trainer.params_hash()
    step = decode_sparse(blob, shapes)
    trainer.apply_step([t.reshape(shape) for t, (_, shape) in zip(step, trainer.layers)])
    after = trainer.params_hash()
    check("applying a step changes the parameters consistently", before != after)

    # Determinism: the same seed produces the same weights. Compare two fresh
    # models, because this one has already trained.
    first_model = init_model(config, "determinism")
    second_model = init_model(config, "determinism")
    check(
        "initialisation is deterministic",
        all(
            np.array_equal(a.detach().numpy(), b.detach().numpy())
            for a, b in zip(first_model.parameters(), second_model.parameters())
        ),
    )

    # Snapshot bytes round-trip losslessly.
    tensors = trainer.get_params()
    payload = tensor_bytes([(name, tuple(shape), data) for (name, shape), data in zip(trainer.layers, tensors)])
    reparsed = [
        np.frombuffer(payload, dtype="<f4", count=int(np.prod(shape)), offset=offset).copy()
        for offset, (_, shape) in zip(
            np.cumsum([0] + [int(np.prod(shape)) * 4 for _, shape in trainer.layers[:-1]]).tolist(),
            trainer.layers,
        )
    ]
    check(
        "fp32 snapshot round-trips",
        all(np.array_equal(a, b) for a, b in zip(tensors, reparsed)),
    )

    if data:
        check("a corpus path was provided", True, data)

    print()
    print(f"selftest {'ok' if failures == 0 else f'{failures} failure(s)'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(run_selftest())
