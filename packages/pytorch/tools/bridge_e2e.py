"""End-to-end check of the stdio bridge, from the daemon's side.

Spawns ``python -m alphaai_pytorch.cli`` exactly as ``alphaai`` does and speaks the
protocol in `docs/PYTORCH.md`:

* ``init`` -> ``ready``: a layout whose ``numel`` matches its tensors, and an
  fp32 payload of exactly that size;
* ``load_params`` -> ``loaded``: the same canonical hash the worker advertises;
* ``snapshot`` -> ``snapshot_data``: contiguous fp32 tensors, and the Python-side
  canonical hash equals the worker's ``paramsHash``;
* ``round_start`` -> ``update``: a real sparse ``sparse-int8-topk-v1`` blob (§6,
  **big-endian**), dequantized and validated as the daemon does, with a checksum
  over the exact payload bytes;
* ``apply_delta`` -> ``applied``: the step is added to the *round-start* weights
  (never the locally trained ones), proven by hashing the resulting parameters;
* ``eval`` -> ``eval_result``; ``set_shard`` -> ``shard_set``; an unknown
  message is a non-fatal ``error`` and ``ping`` still answers ``pong``;
* ``shutdown`` -> ``bye``, and the process exits 0.

Run: ``python packages/pytorch/tools/bridge_e2e.py`` from the repository root
(or from `packages/pytorch`). It returns 0 when every check passes.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, PACKAGE_ROOT)

from alphaai_pytorch.config import ModelConfig  # noqa: E402
from alphaai_pytorch.sparse import params_hash  # noqa: E402

BYTE_VOCAB = ModelConfig().vocab


def _corpus(work: str) -> str:
    path = os.path.join(work, "corpus.txt")
    text = (
        "alphaai weaves idle machines into one training run.\n"
        "a peer trains on its own byte range and keeps the model local.\n"
        "once per round the swarm exchanges a sparse int8 pseudogradient.\n"
    ) * 8
    with open(path, "wb") as handle:
        handle.write(text.encode("utf-8"))
    return path


def _read_message(proc: subprocess.Popen[str], seen: list[dict]) -> dict:
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(
                f"worker closed its stdout; stderr follows:\n{proc.stderr.read()}"
            )
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AssertionError(f"stdout is not JSON: {line[:200]!r} ({exc})") from exc
        assert isinstance(message, dict) and "t" in message, f"bad message {message!r}"
        seen.append(message)
        return message


def _send(proc: subprocess.Popen[str], message: dict) -> None:
    proc.stdin.write(json.dumps(message) + "\n")
    proc.stdin.flush()


def _expect(proc: subprocess.Popen[str], kind: str, seen: list[dict]) -> dict:
    while True:
        message = _read_message(proc, seen)
        if message["t"] == kind:
            return message
        assert message["t"] in ("log", "heartbeat"), f"expected {kind!r}, got {message}"


def _parse_sparse(payload_b64: str, tensors: list[dict]) -> tuple[int, int]:
    """Parse a §6 blob exactly as the daemon does; return (coordinates, numel)."""
    blob = base64.b64decode(payload_b64, validate=True)
    offset = 0
    sent = 0
    total = 0
    for entry in tensors:
        size = math.prod(int(dim) for dim in entry["shape"])
        total += size
        if offset + 4 > len(blob):
            raise AssertionError(f"{entry['name']}: truncated count")
        (count,) = struct.unpack(">I", blob[offset : offset + 4])
        offset += 4
        assert 0 <= count <= size, f"{entry['name']}: {count} indices for {size}"
        if count:
            raw = blob[offset : offset + 4 * count]
            assert len(raw) == 4 * count, f"{entry['name']}: truncated indices"
            indices = struct.unpack(f">{count}I", raw)
            offset += 4 * count
            values = blob[offset : offset + count]
            assert len(values) == count, f"{entry['name']}: truncated values"
            offset += count
            assert indices[-1] < size, f"{entry['name']}: index out of range"
            assert all(b > a for a, b in zip(indices, indices[1:])), "indices not increasing"
            assert len(set(indices)) == count, "indices repeat"
        if offset + 4 > len(blob):
            raise AssertionError(f"{entry['name']}: truncated scale")
        (scale,) = struct.unpack(">f", blob[offset : offset + 4])
        offset += 4
        assert math.isfinite(scale), f"{entry['name']}: scale is not finite"
        if count:
            assert scale > 0, f"{entry['name']}: non-positive scale {scale!r}"
        sent += count
    assert offset == len(blob), f"{len(blob) - offset} trailing bytes in the sparse blob"
    return sent, total


def _snapshot_arrays(message: dict) -> list["np.ndarray"]:
    """Decode a snapshot exactly as the daemon does: contiguous fp32 tensors."""
    payload = base64.b64decode(message["payload"], validate=True)
    offset = 0
    arrays: list["np.ndarray"] = []
    for entry in message["tensors"]:
        size = math.prod(int(dim) for dim in entry["shape"])
        assert int(entry["offset"]) == offset, f"{entry['name']}: offset is not contiguous"
        assert int(entry["bytes"]) == size * 4, f"{entry['name']}: bytes do not match its shape"
        raw = payload[offset : offset + size * 4]
        assert len(raw) == size * 4, f"{entry['name']}: payload is truncated"
        arrays.append(np.frombuffer(raw, dtype="<f4").astype(np.float32).copy())
        offset += size * 4
    assert offset == len(payload), f"{len(payload) - offset} trailing bytes in the snapshot"
    return arrays


def _hash_of(tensors: list[dict], arrays: list["np.ndarray"]) -> str:
    return params_hash(
        [
            (entry["name"], tuple(int(dim) for dim in entry["shape"]), array)
            for entry, array in zip(tensors, arrays)
        ]
    )


def _step_blob(tensors: list[dict]) -> tuple[bytes, list["np.ndarray"]]:
    """A valid step: +1.0 on the first coordinate of the first tensor."""
    parts: list[bytes] = []
    step: list["np.ndarray"] = []
    for index, entry in enumerate(tensors):
        size = math.prod(int(dim) for dim in entry["shape"])
        dense = np.zeros(size, dtype=np.float32)
        if index == 0:
            dense[0] = 1.0
            parts.append(struct.pack(">I", 1))
            parts.append(struct.pack(">I", 0))
            parts.append(struct.pack(">b", 1))
            parts.append(struct.pack(">f", np.float32(1.0)))
        else:
            # A zero-count tensor still carries its scale in the §6 layout.
            parts.append(struct.pack(">I", 0))
            parts.append(struct.pack(">f", np.float32(1.0)))
        step.append(dense)
    return b"".join(parts), step


def main() -> int:
    work = tempfile.mkdtemp(prefix="alphaai-e2e-")
    corpus = _corpus(work)
    corpus_size = os.path.getsize(corpus)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    env["PYTHONPATH"] = PACKAGE_ROOT + os.pathsep + env.get("PYTHONPATH", "")

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "alphaai_pytorch.cli",
            "--model",
            "llm-33m",
            "--layers",
            "2",
            "--d-model",
            "64",
            "--heads",
            "4",
            "--vocab",
            str(BYTE_VOCAB),
            "--seq-len",
            "32",
            "--device",
            "cpu",
            "--dtype",
            "fp32",
            "--data",
            corpus,
            "--inner-steps",
            "4",
            "--batch-size",
            "2",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    watchdog = threading.Timer(240.0, proc.kill)
    watchdog.start()
    seen: list[dict] = []
    failures: list[str] = []
    began = time.time()

    def check(name: str, fn) -> None:
        try:
            fn()
        except AssertionError as exc:
            failures.append(f"FAIL {name}: {exc}")
        except Exception as exc:  # noqa: BLE001
            failures.append(f"FAIL {name}: {type(exc).__name__}: {exc}")
        else:
            print(f"PASS {name}")

    try:
        _send(proc, {"t": "init", "seed": "e2e-init", "device": "cpu", "dtype": "fp32"})
        ready = _expect(proc, "ready", seen)
        tensors: list[dict] = ready["tensors"]
        numel = sum(math.prod(int(dim) for dim in entry["shape"]) for entry in tensors)

        def ready_is_sane() -> None:
            assert str(ready["arch"]).startswith("transformer/"), f"arch is {ready['arch']!r}"
            assert int(ready["numel"]) == numel, "ready numel does not match its tensors"
            assert len(str(ready["paramsHash"])) == 64, "paramsHash is not a SHA-256"
            assert str(ready["device"]).startswith("cpu"), f"device is {ready['device']}"
            payload = base64.b64decode(str(ready["payload"]), validate=True)
            assert len(payload) == numel * 4, f"ready payload is {len(payload)} bytes for {numel} floats"
            assert [entry["name"] for entry in tensors], "ready has no tensors"

        check("ready describes the model", ready_is_sane)

        def load_is_sane() -> None:
            _send(
                proc,
                {
                    "t": "load_params",
                    "version": 0,
                    "numel": numel,
                    "tensors": tensors,
                    "payload": ready["payload"],
                },
            )
            loaded = _expect(proc, "loaded", seen)
            assert loaded["paramsHash"] == ready["paramsHash"], "load changed the parameters"
            assert int(loaded["version"]) == 0

        check("load_params accepts the ready payload with the same hash", load_is_sane)

        before = _expect_once(proc, {"t": "snapshot"}, "snapshot_data", seen)
        before_arrays = _snapshot_arrays(before)

        check(
            "snapshot is contiguous and hashes to the worker's paramsHash",
            lambda: _assert(
                _hash_of(tensors, before_arrays) == str(ready["paramsHash"]),
                "the snapshot's canonical hash differs from ready",
            ),
        )

        update = None

        def round_is_sane() -> None:
            nonlocal update
            _send(
                proc,
                {
                    "t": "round_start",
                    "round": 0,
                    "seed": "e2e-seed-0",
                    "rank": 0,
                    "shard": {"start": 0, "end": corpus_size},
                    "seqLen": 32,
                    "innerSteps": 4,
                    "batchSize": 2,
                    "lrInner": 2e-3,
                    "pseudogradient": {"topK": 0.1, "format": "sparse-int8-topk-v1"},
                },
            )
            message = _expect(proc, "update", seen)
            assert int(message["round"]) == 0
            assert str(message["payload"]), "update has no payload"
            sent, total = _parse_sparse(str(message["payload"]), tensors)
            assert sent == int(message["k"]), f"header k {message['k']} != {sent} parsed"
            assert total == numel, f"parsed numel {total} != {numel}"
            assert sent < total, "the update is not sparse"
            stats = message["stats"]
            assert int(stats["tokens"]) > 0, "the round trained no tokens"
            assert int(stats["steps"]) > 0, "the round took no inner steps"
            assert float(stats["timeMs"]) >= 0
            assert math.isfinite(float(stats["loss"])), "the round loss is not finite"
            blob = base64.b64decode(str(message["payload"]), validate=True)
            assert stats["checksum"] == hashlib.sha256(blob).hexdigest(), "checksum does not cover the payload"
            update = message

        check("round_start returns a valid sparse update", round_is_sane)

        def apply_is_sane() -> None:
            assert update is not None
            blob, step = _step_blob(tensors)
            _send(
                proc,
                {
                    "t": "apply_delta",
                    "version": 0,
                    "format": "sparse-int8-topk-v1",
                    "payload": base64.b64encode(blob).decode("ascii"),
                },
            )
            applied = _expect(proc, "applied", seen)
            expected = [
                (before_arrays[i].astype(np.float32) + step[i].astype(np.float32)).astype(np.float32)
                for i in range(len(tensors))
            ]
            assert applied["paramsHash"] == _hash_of(tensors, expected), (
                "apply_delta did not add the step to the round-start weights"
            )
            assert applied["paramsHash"] != ready["paramsHash"], "apply_delta did not change weights"

            after = _expect_once(proc, {"t": "snapshot"}, "snapshot_data", seen)
            after_arrays = _snapshot_arrays(after)
            worst = max(
                float(np.max(np.abs(after_arrays[i] - expected[i]))) for i in range(len(tensors))
            )
            assert worst == 0.0, f"the applied weights differ from θ_start + step by {worst}"
            assert _hash_of(tensors, after_arrays) == applied["paramsHash"], (
                "the snapshot hash differs from applied"
            )

        check("apply_delta applies the step to the round-start weights", apply_is_sane)

        second = None

        def second_round_is_different() -> None:
            nonlocal second
            _send(
                proc,
                {
                    "t": "round_start",
                    "round": 1,
                    "seed": "e2e-seed-1",
                    "rank": 0,
                    "shard": {"start": 0, "end": corpus_size},
                    "seqLen": 32,
                    "innerSteps": 4,
                    "batchSize": 2,
                },
            )
            second = _expect(proc, "update", seen)
            assert int(second["round"]) == 1
            assert second["payload"] != update["payload"], "two rounds with different seeds sent the same update"

        check("a new round sends a different update", second_round_is_different)

        def eval_is_sane() -> None:
            _send(proc, {"t": "eval", "seed": "e2e-eval", "maxBatches": 4, "seqLen": 32, "batchSize": 2})
            result = _expect(proc, "eval_result", seen)
            assert math.isfinite(float(result["loss"])), "eval loss is not finite"
            assert int(result["samples"]) > 0 and int(result["tokens"]) > 0

        check("eval returns a finite held-out loss", eval_is_sane)

        def shard_is_sane() -> None:
            _send(proc, {"t": "set_shard", "shard": {"start": 0, "end": corpus_size // 2}})
            reply = _expect(proc, "shard_set", seen)
            assert int(reply["shard"]["end"]) == corpus_size // 2, "the shard was not accepted"

        check("set_shard updates the worker's shard", shard_is_sane)

        def bad_message_is_survivable() -> None:
            _send(proc, {"t": "nonsense"})
            message = _read_message(proc, seen)
            assert message["t"] == "error", f"expected an error, got {message}"
            _send(proc, {"t": "ping"})
            message = _expect(proc, "pong", seen)
            assert "at" in message

        check("an unknown message is non-fatal", bad_message_is_survivable)

        def stdout_is_pure_json() -> None:
            for message in seen:
                assert isinstance(message, dict) and "t" in message

        check("every stdout line is one protocol message", stdout_is_pure_json)

        _send(proc, {"t": "shutdown"})
        try:
            code = proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            code = proc.wait()
        check("worker exits 0 after shutdown", lambda: _assert(code == 0, f"exit code {code}"))
    finally:
        watchdog.cancel()
        if proc.poll() is None:
            proc.kill()
        try:
            proc.stdin.close()
        except (BrokenPipeError, ValueError):
            pass
        stderr = proc.stderr.read()
        if failures:
            print("\n".join(failures))
            print("\n--- worker stderr ---\n" + stderr[-4000:])
        elapsed = time.time() - began
        print(
            f"\n{len(seen)} protocol messages, {len(failures)} failures, {elapsed:.1f} s"
        )
    return 1 if failures else 0


def _expect_once(proc: subprocess.Popen[str], message: dict, kind: str, seen: list[dict]) -> dict:
    _send(proc, message)
    return _expect(proc, kind, seen)


def _assert(condition: bool, message: str) -> None:
    assert condition, message


if __name__ == "__main__":
    raise SystemExit(main())
