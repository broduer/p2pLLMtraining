"""
Cross-language consensus check: Python's canonical hash must equal Node's.

    python packages/pytorch/alphaai_pytorch/tools/crosscheck.py write data.json
    node packages/core/test/crosscheck.ts data.json verify

`write` produces deterministic tensors, their fp32 payload and Python's
`params_hash`. `verify` rebuilds the params in TypeScript and prints its hash;
the two hashes must be identical or a run could never reach consensus.
"""

from __future__ import annotations

import base64
import json
import sys

import numpy as np

from alphaai_pytorch.sparse import params_hash, tensor_bytes


def make_tensors() -> list[tuple[str, tuple[int, ...], "np.ndarray"]]:
    rng = np.random.default_rng(1234)
    names = [("embed.weight", (97, 16)), ("blk.0.attn.qkv.weight", (48, 16)), ("norm.weight", (16,))]
    out = []
    for name, shape in names:
        out.append((name, shape, rng.standard_normal(shape).astype(np.float32) * 0.37))
    return out


def write(path: str) -> None:
    tensors = make_tensors()
    payload = tensor_bytes(tensors)
    offset = 0
    described = []
    for name, shape, data in tensors:
        described.append({"name": name, "shape": list(shape), "offset": offset, "bytes": int(data.nbytes)})
        offset += int(data.nbytes)
    document = {
        "format": "fp32",
        "version": 1,
        "numel": sum(int(np.prod(shape)) for _, shape, _ in tensors),
        "tensors": described,
        "payload": base64.b64encode(payload).decode("ascii"),
        "hash": params_hash(tensors),
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(document, handle)
    print(json.dumps({"pythonHash": document["hash"], "bytes": len(payload)}))


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] != "write":
        print("usage: crosscheck.py write <path>", file=sys.stderr)
        raise SystemExit(2)
    write(sys.argv[2])
