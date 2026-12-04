"""
The sparse int8 update format, bit-compatible with the TypeScript control plane.

Per tensor, in canonical order:

    u32 count | u32[count] indices | i8[count] values | f32 scale

and the canonical parameter hash quantises each tensor to int8 with its own
per-tensor scale and hashes `name|shape|len` followed by the int8 bytes -- the
same construction as `packages/core/src/params.ts`. The two must agree, or a run
would never reach consensus; `tools/crosscheck.py` proves they do.
"""

from __future__ import annotations

import hashlib
import struct

import numpy as np

FORMAT = "sparse-int8-topk-v1"


def _as_f32(tensor: "np.ndarray") -> "np.ndarray":
    return np.asarray(tensor, dtype=np.float32)


def tensor_scale(data: "np.ndarray") -> float:
    """f64 scale from the f32 values, exactly as the TypeScript side computes it."""
    if data.size == 0:
        return 1e-12
    maximum = float(np.max(np.abs(data.astype(np.float64))))
    return max(1e-12, maximum / 127.0)


def quantize(data: "np.ndarray", scale: float | None = None) -> tuple["np.ndarray", float]:
    """Round half up in f64 (JS `Math.round`), clamp to int8."""
    values = data.astype(np.float64)
    used = tensor_scale(data) if scale is None else scale
    scaled = values / used
    rounded = np.floor(scaled + 0.5)
    clamped = np.clip(rounded, -127, 127).astype(np.int8)
    return clamped, used


def dequantize(values: "np.ndarray", scale: float) -> "np.ndarray":
    """Exactly the TypeScript decode: int8 * f32(scale) in f32."""
    return (values.astype(np.float32) * np.float32(scale)).astype(np.float32)


def params_hash(tensors: list[tuple[str, tuple[int, ...], "np.ndarray"]]) -> str:
    """
    The canonical hash, byte for byte as `paramsHash` in packages/core:

        sha256( sha256(count) | sha256(name|shape|len) | int8(values) | ... )

    The count is hashed first (not appended as text), and every tensor
    contributes its header and its int8 values in canonical order.
    """
    parts: list[bytes] = [hashlib.sha256(str(len(tensors)).encode("utf-8")).digest()]
    for name, shape, data in tensors:
        flat = np.asarray(data, dtype=np.float32).reshape(-1)
        header = hashlib.sha256(
            f"{name}|{'x'.join(str(int(dim)) for dim in shape)}|{flat.size}".encode("utf-8")
        ).digest()
        values, _ = quantize(flat)
        parts.append(header)
        parts.append(values.tobytes())
    return hashlib.sha256(b"".join(parts)).hexdigest()


def _top_k_indices(data: "np.ndarray", keep: int) -> "np.ndarray":
    size = data.size
    if keep >= size:
        return np.arange(size, dtype=np.uint32)
    absolute = np.abs(data)
    # argpartition is O(n): the k largest magnitudes, at this tensor's own scale.
    part = np.argpartition(-absolute, keep - 1)[:keep]
    return np.sort(part).astype(np.uint32)


def sparsify_tensor(data: "np.ndarray", fraction: float) -> tuple["np.ndarray", "np.ndarray", float]:
    values = _as_f32(data)
    size = values.size
    if size == 0:
        return np.zeros(0, dtype=np.uint32), np.zeros(0, dtype=np.int8), 1e-12

    keep = max(1, min(size, int(round(size * max(1e-6, min(1.0, fraction))))))
    indices = _top_k_indices(values, keep)
    selected = values[indices]
    scale = tensor_scale(selected) if np.any(selected) else tensor_scale(values)
    # Round half up on the selected values, with the per-tensor scale.
    quantised = np.floor(selected.astype(np.float64) / scale + 0.5)
    quantised = np.clip(quantised, -127, 127).astype(np.int8)
    return indices, quantised, float(np.float32(scale))


def encode(tensors: list[tuple["np.ndarray", "np.ndarray", float]]) -> bytes:
    """Count and indices are big-endian, as in the TypeScript codec."""
    parts: list[bytes] = []
    for indices, values, scale in tensors:
        parts.append(struct.pack(">I", len(indices)))
        parts.append(indices.astype(">u4").tobytes())
        parts.append(values.astype(np.int8).tobytes())
        parts.append(struct.pack(">f", np.float32(scale)))
    return b"".join(parts)


def sparsify(
    deltas: list["np.ndarray"], fraction: float
) -> tuple[bytes, list["np.ndarray"], int]:
    """Return the wire blob, the dense reconstruction, and the coordinate count."""
    encoded: list[tuple["np.ndarray", "np.ndarray", float]] = []
    decoded: list["np.ndarray"] = []
    selected = 0
    for delta in deltas:
        flat = np.asarray(delta, dtype=np.float32).reshape(-1)
        indices, values, scale = sparsify_tensor(flat, fraction)
        encoded.append((indices, values, scale))
        dense = np.zeros(flat.size, dtype=np.float32)
        dense[indices] = dequantize(values, scale)
        decoded.append(dense)
        selected += int(indices.size)
    return encode(encoded), decoded, selected


def decode_sparse(blob: bytes, shapes: list[tuple[int, ...]]) -> list["np.ndarray"]:
    """Decode the wire blob into dense f32 tensors, validating every field."""
    offset = 0
    tensors: list["np.ndarray"] = []
    for shape in shapes:
        size = int(np.prod(shape))
        if offset + 4 > len(blob):
            raise ValueError("sparse payload ended early")
        (count,) = struct.unpack_from(">I", blob, offset)
        offset += 4
        if count > size:
            raise ValueError(f"sparse tensor declares {count} indices of {size}")
        if offset + count * 4 + count + 4 > len(blob):
            raise ValueError("sparse payload is truncated")
        indices = np.frombuffer(blob, dtype=">u4", count=count, offset=offset).astype(np.uint32).copy()
        offset += count * 4
        if count > 0 and (int(indices.max()) >= size or np.any(np.diff(indices.astype(np.int64)) <= 0)):
            raise ValueError("sparse indices are out of range or unsorted")
        values = np.frombuffer(blob, dtype=np.int8, count=count, offset=offset).copy()
        offset += count
        (scale,) = struct.unpack_from(">f", blob, offset)
        offset += 4
        if not np.isfinite(scale) or scale < 0:
            raise ValueError("sparse tensor has an invalid scale")
        dense = np.zeros(size, dtype=np.float32)
        dense[indices] = dequantize(values, float(np.float32(scale)))
        tensors.append(dense)
    if offset != len(blob):
        raise ValueError(f"sparse payload has {len(blob) - offset} extra bytes")
    return tensors


def dense_of(tensors: list["np.ndarray"], shapes: list[tuple[int, ...]]) -> list["np.ndarray"]:
    if len(tensors) != len(shapes):
        raise ValueError("tensor count does not match the model")
    return [t.reshape(shape) for t, shape in zip(tensors, shapes)]


def tensor_bytes(tensors: list[tuple[str, tuple[int, ...], "np.ndarray"]]) -> bytes:
    """The lossless fp32 payload the daemon uses for snapshots and checkpoints."""
    return b"".join(np.asarray(data, dtype=np.float32).tobytes() for _, _, data in tensors)
