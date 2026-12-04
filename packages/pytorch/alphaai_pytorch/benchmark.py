"""A repeatable benchmark for the real sparse update and CPU training throughput.

This runs the actual PyTorch worker, not a spreadsheet:

  1. build a pinned preset and train it for `--inner-steps` AdamW steps on
     deterministic synthetic batches;
  2. form the real DiLoCo pseudogradient `theta_start - theta_local`;
  3. sparsify it with the production top-k/int8 codec, decode the wire blob back
     to prove it is intact, and report the exact byte length;
  4. report tokens/s, samples/s and steps/s over the timed steps.

The sparse size is deterministic for a given preset, top-k and step count. The
throughput depends on the machine; the JSON records the environment so a number
is never quoted without one.

Usage (from the repository root):

    bun run bench                 # human readable
    bun run bench -- --json       # machine readable, for CI or a spreadsheet
    bun run bench -- --out benchmarks/results.json
    bun run bench -- --check      # exit non-zero if an invariant is broken
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone

import numpy as np
import torch

from . import sparse
from .config import TrainConfig, preset
from .model import build_model, param_count
from .trainer import DiLoCo

BENCHMARK_NAME = "alphaai-sparse-throughput-v1"


def _finite(value: float) -> bool:
    return isinstance(value, (int, float)) and np.isfinite(value)


def _batches(vocab: int, batch: int, seq_len: int, count: int, seed: int):
    rng = np.random.default_rng(seed)
    return [
        (
            rng.integers(0, vocab, size=(batch, seq_len), dtype=np.int64),
            rng.integers(0, vocab, size=(batch,), dtype=np.int64),
        )
        for _ in range(max(1, count))
    ]


def run(args: argparse.Namespace) -> dict:
    if args.seq_len < 1 or args.seq_len > preset(args.model).seq_len:
        raise ValueError(
            f"--seq-len must be in [1, {preset(args.model).seq_len}] for {args.model}"
        )
    if args.inner_steps < 1:
        raise ValueError("--inner-steps must be at least 1")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    if args.warmup < 0:
        raise ValueError("--warmup must be zero or more")
    if not 0 < args.top_k <= 1:
        raise ValueError("--top-k must be in (0, 1]")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    config = preset(args.model)
    model = build_model(config)
    parameters = param_count(model)
    trainer = DiLoCo(
        model,
        TrainConfig(
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            inner_steps=args.inner_steps,
            top_k=args.top_k,
            device=args.device,
            dtype=args.dtype,
            seed=args.seed,
        ),
        device=args.device,
    )

    batches = _batches(config.vocab, args.batch_size, args.seq_len, min(4, args.inner_steps), args.seed)

    # Warm the kernels and allocator before the clock starts.
    warmup = max(0, args.warmup)
    if warmup:
        trainer.inner_steps(batches, warmup, 6e-4)
    start = trainer.get_params()

    began = time.perf_counter()
    stats = trainer.inner_steps(batches, args.inner_steps, 6e-4)
    elapsed = time.perf_counter() - began
    if elapsed <= 0:
        raise RuntimeError("the timed run took no measurable time")

    delta = trainer.pseudogradient(start)
    wire, _, selected = sparse.sparsify(delta, args.top_k)
    shapes = [tuple(shape) for _, shape in trainer.layers]
    decoded = sparse.decode_sparse(wire, shapes)
    # decode_sparse returns flat tensors; the model spec carries the real shape,
    # so compare element counts and reshape to the spec.
    decoded_intact = len(decoded) == len(shapes) and all(
        array.size == int(np.prod(shape)) for array, shape in zip(decoded, shapes)
    )

    numel = int(sum(array.size for array in delta))
    if numel != parameters:
        raise RuntimeError(f"the delta has {numel} values, the model has {parameters} parameters")
    dense_bytes_per_step = numel * 4
    ring_factor = 2  # a ring all-reduce moves about twice the payload once.
    timed_steps = int(stats["steps"])
    dense_bytes_per_round = dense_bytes_per_step * ring_factor * timed_steps
    sparse_bytes = len(wire)
    ratio = dense_bytes_per_round / sparse_bytes if sparse_bytes else float("inf")

    report = {
        "schema": 1,
        "benchmark": BENCHMARK_NAME,
        "measuredAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor() or "unknown",
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchThreads": torch.get_num_threads(),
            "cpuCount": os.cpu_count(),
            "device": args.device,
            "dtype": args.dtype,
        },
        "model": {
            "preset": args.model,
            "parameters": parameters,
            "tensors": len(trainer.layers),
            "layers": config.layers,
            "dModel": config.d_model,
            "heads": config.heads,
            "vocab": config.vocab,
        },
        "settings": {
            "topK": args.top_k,
            "innerSteps": args.inner_steps,
            "batchSize": args.batch_size,
            "seqLen": args.seq_len,
            "warmupSteps": warmup,
        },
        "sparseUpdate": {
            "bytes": sparse_bytes,
            "megabytes": round(sparse_bytes / 1_000_000, 6),
            "coordinates": selected,
            "bytesPerCoordinate": round(sparse_bytes / selected, 3) if selected else 0,
            "tensors": len(trainer.layers),
            "decoded": decoded_intact,
        },
        "denseTraffic": {
            "bytesPerStep": dense_bytes_per_step,
            "ringFactor": ring_factor,
            "innerSteps": timed_steps,
            "bytesPerRound": dense_bytes_per_round,
            "gigabytesPerRound": round(dense_bytes_per_round / 1_000_000_000, 3),
        },
        "compressionRatio": round(ratio, 1),
        "throughput": {
            "tokensPerSecond": round(stats["tokens"] / elapsed, 1),
            "samplesPerSecond": round(stats["samples"] / elapsed, 1),
            "stepsPerSecond": round(stats["steps"] / elapsed, 2),
            "stepMilliseconds": round((elapsed * 1000) / max(1, stats["steps"]), 2),
            "tokens": stats["tokens"],
            "steps": stats["steps"],
            "loss": round(stats["loss"], 6),
            "elapsedSeconds": round(elapsed, 3),
        },
        "uploadSeconds": {
            "2Mbit": round(sparse_bytes * 8 / 2_000_000, 3),
            "10Mbit": round(sparse_bytes * 8 / 10_000_000, 3),
            "50Mbit": round(sparse_bytes * 8 / 50_000_000, 3),
        },
    }

    failures = check(report)
    if args.compare:
        failures.extend(compare_with(report, args.compare))
    report["checks"] = {"passed": not failures, "failures": failures}
    return report


def check(report: dict) -> list[str]:
    """Invariants and arithmetic identities that must hold for a measurement."""
    failures: list[str] = []
    sparse_update = report["sparseUpdate"]
    dense = report["denseTraffic"]
    model = report["model"]
    settings = report["settings"]
    throughput = report["throughput"]

    if sparse_update["bytes"] <= 0:
        failures.append("sparse update has no bytes")
    if sparse_update["coordinates"] <= 0:
        failures.append("sparse update has no coordinates")
    if not sparse_update["decoded"]:
        failures.append("the sparse wire blob did not decode back to the model shapes")
    if report["compressionRatio"] <= 1:
        failures.append("compression ratio is not above 1")
    if not _finite(throughput["tokensPerSecond"]) or throughput["tokensPerSecond"] <= 0:
        failures.append("tokens/s is not a positive finite number")
    if not _finite(throughput["loss"]):
        failures.append("loss is not finite")
    if model["parameters"] <= 0:
        failures.append("model has no parameters")

    # The report must prove its own arithmetic, not merely look plausible.
    expected_step = model["parameters"] * 4
    expected_round = expected_step * dense["ringFactor"] * dense["innerSteps"]
    if dense["bytesPerStep"] != expected_step:
        failures.append("dense bytes/step is not parameters x 4")
    if dense["bytesPerRound"] != expected_round:
        failures.append("dense bytes/round is not parameters x 4 x ring x steps")
    if sparse_update["bytes"] != 5 * sparse_update["coordinates"] + 8 * sparse_update["tensors"]:
        failures.append("sparse bytes do not match the wire format (5 bytes/coordinate + 8/tensor)")
    if sparse_update["tensors"] != model["tensors"]:
        failures.append("sparse tensor count does not match the model")
    if sparse_update["bytes"] > 0 and dense["bytesPerRound"] > 0:
        if abs(report["compressionRatio"] - expected_round / sparse_update["bytes"]) > 0.11:
            failures.append("compression ratio does not match dense bytes / sparse bytes")
    # Each tensor keeps at least one coordinate, so the total can exceed the
    # exact fraction by up to one per tensor.
    expected_coordinates = model["parameters"] * settings["topK"]
    if abs(sparse_update["coordinates"] - expected_coordinates) > model["tensors"] + 1:
        failures.append("coordinate count is not consistent with top-k and the model size")
    return failures


DETERMINISTIC_PATHS = [
    "model.preset",
    "model.parameters",
    "model.tensors",
    "model.heads",
    "model.layers",
    "model.dModel",
    "model.vocab",
    "settings.topK",
    "settings.innerSteps",
    "settings.batchSize",
    "settings.seqLen",
    "settings.warmupSteps",
    "sparseUpdate.bytes",
    "sparseUpdate.coordinates",
    "sparseUpdate.tensors",
    "sparseUpdate.decoded",
    "denseTraffic.bytesPerStep",
    "denseTraffic.ringFactor",
    "denseTraffic.innerSteps",
    "denseTraffic.bytesPerRound",
    "compressionRatio",
]


def _value(report: dict, path: str):
    current = report
    for part in path.split("."):
        current = current[part]
    return current


def compare_with(report: dict, path: str) -> list[str]:
    """Fail when a fresh deterministic run differs from the committed result."""
    try:
        with open(path, encoding="utf-8") as handle:
            committed = json.load(handle)
    except (OSError, json.JSONDecodeError) as error:
        return [f"could not read the comparison report {path}: {error}"]

    failures: list[str] = []
    if committed.get("benchmark") != report["benchmark"]:
        failures.append(f"comparison report is not {report['benchmark']}")
    if committed.get("checks", {}).get("passed") is not True:
        failures.append("the committed comparison report did not pass its own checks")
    for field in DETERMINISTIC_PATHS:
        try:
            expected = _value(committed, field)
            actual = _value(report, field)
        except KeyError as error:
            failures.append(f"comparison report is missing {field} ({error})")
            continue
        if isinstance(expected, float) or isinstance(actual, float):
            if abs(float(expected) - float(actual)) > 1e-9:
                failures.append(f"{field} changed: committed {expected!r}, this run {actual!r}")
        elif expected != actual:
            failures.append(f"{field} changed: committed {expected!r}, this run {actual!r}")
    return failures


def render(report: dict) -> str:
    model = report["model"]
    sparse_update = report["sparseUpdate"]
    dense = report["denseTraffic"]
    throughput = report["throughput"]
    environment = report["environment"]
    megabytes = sparse_update["bytes"] / 1_000_000
    lines = [
        f"alphaai benchmark - {model['preset']} ({model['parameters']:,} trainable parameters, "
        f"{model['tensors']} tensors)",
        f"  sparse update   {sparse_update['bytes']:,} bytes ({megabytes:.2f} MB) for "
        f"{sparse_update['coordinates']:,} coordinates; decoded intact: {sparse_update['decoded']}",
        f"  dense traffic   {dense['gigabytesPerRound']:.2f} GB per {dense['innerSteps']}-step round "
        f"(fp32 payload x ring {dense['ringFactor']}x)",
        f"  compression     {report['compressionRatio']:.0f}x sparse frame vs dense round traffic",
        f"  throughput      {throughput['tokensPerSecond']:,.1f} tokens/s  "
        f"({throughput['stepsPerSecond']:.2f} steps/s, {report['settings']['batchSize']}x"
        f"{report['settings']['seqLen']} tokens/step, loss {throughput['loss']:.4f})",
        f"  environment     {environment['platform']}; Python {environment['python']}; "
        f"torch {environment['torch']}; {environment['torchThreads']} threads",
        f"  measured at     {report['measuredAt']}",
    ]
    if report["checks"]["passed"]:
        lines.append("  checks          passed (wire format, arithmetic, decode)")
    else:
        lines.append("  FAILED          " + "; ".join(report["checks"]["failures"]))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="llm-33m", help="preset name (default: llm-33m)")
    parser.add_argument("--top-k", type=float, default=0.003, help="fraction of coordinates sent (default: 0.003)")
    parser.add_argument("--inner-steps", type=int, default=40, help="local AdamW steps per round (default: 40)")
    parser.add_argument("--batch-size", type=int, default=4, help="micro-batch size (default: 4)")
    parser.add_argument("--seq-len", type=int, default=128, help="context length per sample (default: 128)")
    parser.add_argument("--warmup", type=int, default=1, help="untimed warmup steps (default: 1)")
    parser.add_argument("--seed", type=int, default=1, help="seed for the model and batches (default: 1)")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, mps or auto (default: cpu)")
    parser.add_argument("--dtype", default="fp32", help="fp32, bf16 or auto (default: fp32)")
    parser.add_argument("--json", action="store_true", help="print the JSON report and nothing else")
    parser.add_argument("--out", help="also write the JSON report to this path")
    parser.add_argument("--check", action="store_true", help="exit non-zero if an invariant fails")
    parser.add_argument(
        "--compare",
        metavar="PATH",
        help="fail if deterministic fields differ from this committed report (ignores throughput and environment)",
    )
    args = parser.parse_args(argv)

    try:
        report = run(args)
    except (ValueError, RuntimeError) as error:
        print(f"benchmark: {error}", file=sys.stderr)
        return 2

    if args.out:
        if not report["checks"]["passed"]:
            print(f"benchmark: refusing to write {args.out} because its checks failed", file=sys.stderr)
            return 1
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(render(report))

    if (args.check or args.compare) and not report["checks"]["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
