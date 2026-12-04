"""Reading one byte range of the corpus and sampling deterministic batches."""

from __future__ import annotations

import hashlib
import os

import numpy as np


def _is_continuation(byte: int) -> bool:
    return (byte & 0xC0) == 0x80


def read_shard(path: str, start: int, end: int) -> bytes:
    """
    Read exactly `[start, end)` of the file, aligned to UTF-8 boundaries.

    The start advances past a partial code point and the end retreats to the last
    complete one, so a peer never decodes half a character. It never reads a byte
    outside the range it was assigned.
    """
    size = os.path.getsize(path)
    begin = max(0, min(int(start), size))
    finish = max(begin, min(int(end), size))

    with open(path, "rb") as handle:
        handle.seek(begin)
        block = handle.read(finish - begin)

    aligned = 0
    while aligned < len(block) and _is_continuation(block[aligned]):
        aligned += 1
    tail = len(block)
    while tail > aligned and _is_continuation(block[tail - 1]):
        tail -= 1
    return block[aligned:tail]


def tokenize(text: bytes, eot: int = 256) -> "np.ndarray":
    """
    Byte-level tokens: one id per UTF-8 byte, plus an end-of-shard token.

    A byte-level tokenizer is pinned in the run manifest, so every peer agrees
    on the vocabulary without shipping a trained tokenizer. A BPE tokenizer is on
    the roadmap (docs/PYTORCH.md).
    """
    tokens = np.frombuffer(text, dtype=np.uint8).astype(np.int64)
    return np.concatenate([tokens, np.array([eot], dtype=np.int64)])


def seed_int(seed: str) -> int:
    return int.from_bytes(hashlib.sha256(seed.encode("utf-8")).digest()[:8], "big")


def batches(
    tokens: "np.ndarray",
    seq_len: int,
    batch_size: int,
    steps: int,
    seed: str,
    rank: int,
) -> list[tuple["np.ndarray", "np.ndarray"]]:
    """
    `steps` batches of `batch_size` windows, all sampled from this shard.

    The generator is seeded from the round's seed plus the peer rank, so a peer
    that replays a round sees exactly the same batches. A short shard repeats
    its tokens rather than sampling out of range.
    """
    window = seq_len + 1
    if tokens.size < window:
        if tokens.size == 0:
            raise ValueError("this shard is empty")
        tokens = np.concatenate([tokens, np.tile(tokens, (window // tokens.size) + 1)])

    rng = np.random.default_rng(seed_int(f"{seed}|{rank}"))
    limit = tokens.size - window
    out: list[tuple["np.ndarray", "np.ndarray"]] = []
    for _ in range(max(1, steps)):
        starts = rng.integers(0, limit + 1, size=max(1, batch_size))
        x = np.stack([tokens[at : at + seq_len] for at in starts])
        y = np.stack([tokens[at + seq_len] for at in starts])
        out.append((x, y))
    return out
