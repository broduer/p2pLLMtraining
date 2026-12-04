"""
The stdio bridge to the AlphaAI daemon.

One JSON object per line on stdin and stdout. Every reply echoes the request's
`id`, so a slow round can never be mistaken for another. No socket, no port, no
crypto: the daemon owns all of that.
"""

from __future__ import annotations

import base64
import hashlib
import json
import struct
import sys
import time
import traceback

import numpy as np
import torch

from .config import ModelConfig, TrainConfig
from .data import batches as make_batches, read_shard, tokenize
from .model import build_model, param_count
from .sparse import decode_sparse, dense_of, encode, sparsify, tensor_bytes
from .trainer import DiLoCo, init_model


def _log(level: str, message: str, **fields) -> None:
    payload = {"t": "log", "level": level, "message": message, **fields}
    sys.stderr.write(json.dumps(payload) + "\n")
    sys.stderr.flush()


def _emit(message: dict) -> None:
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Worker:
    def __init__(self, config: ModelConfig, train: TrainConfig, data_path: str | None) -> None:
        self.config = config
        self.train_config = train
        self.data_path = data_path
        self.device = train.device
        self.model = None
        self.trainer: DiLoCo | None = None
        self.shard = {"start": 0, "end": 0}
        self.residual: list["np.ndarray"] | None = None
        # The round-start weights: the outer step is applied to these, not to the
        # weights the local loop ended on. That is what makes every peer end a
        # round bit-identical to the coordinator.
        self.start_params: list["np.ndarray"] | None = None
        self.last_round: dict | None = None
        self.params_bytes = 0

    def boot(self, seed: str) -> None:
        self.model = init_model(self.config, seed, self.device)
        self.trainer = DiLoCo(self.model, self.train_config, self.device)
        self.params_bytes = param_count(self.model) * 4
        _log("info", "worker ready", params=param_count(self.model), device=str(self.trainer.device))

    def ready_message(self, seed: str) -> dict:
        assert self.trainer is not None
        tensors = self.trainer.get_params()
        spec = self.trainer.tensor_spec()
        payload = tensor_bytes([(entry["name"], tuple(entry["shape"]), data) for entry, data in zip(spec, tensors)])
        offset = 0
        described = []
        for entry, data in zip(spec, tensors):
            described.append(
                {
                    "name": entry["name"],
                    "shape": entry["shape"],
                    "offset": offset,
                    "bytes": int(np.asarray(data, dtype=np.float32).nbytes),
                }
            )
            offset += int(np.asarray(data, dtype=np.float32).nbytes)
        return {
            "t": "ready",
            "arch": f"transformer/{self.config.layers}x{self.config.d_model}",
            "seed": seed,
            "numel": param_count(self.model),
            "tensors": described,
            "paramsHash": self.trainer.params_hash(),
            "payload": base64.b64encode(payload).decode("ascii"),
            "device": str(self.trainer.device),
            "dtype": str(self.train_config.dtype),
            "model": self.config.as_dict(),
        }

    # ── parameters ──────────────────────────────────────────────────

    def load_params(self, message: dict) -> dict:
        assert self.trainer is not None
        tensors = message.get("tensors") or []
        payload = base64.b64decode(message.get("payload") or "")
        shapes = [tuple(int(dim) for dim in entry["shape"]) for entry in tensors]
        offset = 0
        parsed: list["np.ndarray"] = []
        for entry, shape in zip(tensors, shapes):
            size = int(np.prod(shape)) * 4
            if entry.get("bytes") != size:
                raise ValueError(f"tensor {entry.get('name')} has the wrong size")
            if offset + size > len(payload):
                raise ValueError("the parameter payload is truncated")
            data = np.frombuffer(payload, dtype="<f4", count=int(np.prod(shape)), offset=offset).astype(np.float32)
            parsed.append(data.reshape(shape))
            offset += size
        if offset != len(payload):
            raise ValueError("the parameter payload has trailing bytes")
        self.trainer.set_params([t.reshape(-1) for t in parsed])
        return {"t": "loaded", "paramsHash": self.trainer.params_hash(), "version": message.get("version")}

    def set_shard(self, message: dict) -> None:
        shard = message.get("shard") or {}
        if "start" in shard and "end" in shard:
            self.shard = {"start": int(shard["start"]), "end": int(shard["end"])}
            self.residual = None

    # ── one round ───────────────────────────────────────────────────

    def round_start(self, message: dict) -> dict:
        assert self.trainer is not None
        self.set_shard(message)
        if not self.data_path:
            raise ValueError("the worker was started without --data")

        top_k = float((message.get("pseudogradient") or {}).get("topK", self.train_config.top_k))
        steps = int(message.get("innerSteps", self.train_config.inner_steps))
        lr = float(message.get("lrInner", self.train_config.lr_inner))
        seq_len = int(message.get("seqLen", self.train_config.seq_len))
        batch_size = int(message.get("batchSize", self.train_config.batch_size))

        text = read_shard(self.data_path, self.shard["start"], self.shard["end"])
        tokens = tokenize(text, eot=self.train_config.eot)
        round_seed = str(message.get("seed", ""))
        rank = int(message.get("rank", 0))
        sampling = make_batches(tokens, seq_len, batch_size, steps, round_seed, rank)

        start = self.trainer.get_params()
        self.start_params = [value.copy() for value in start]
        stats = self.trainer.inner_steps(sampling, steps, lr)
        delta = self.trainer.pseudogradient(start)

        # Error feedback: keep what top-k drops and add it next round.
        carried = [d + r for d, r in zip(delta, self.residual)] if self.residual is not None else delta
        blob, decoded, selected = sparsify(carried, top_k)
        self.residual = [c - d for c, d in zip(carried, decoded)]

        self.last_round = {
            "round": int(message.get("round", 0)),
            "checksum": _sha256(blob),
            "bytes": len(blob),
        }

        return {
            "t": "update",
            "round": message.get("round"),
            "payload": base64.b64encode(blob).decode("ascii"),
            "k": selected,
            "stats": {
                **stats,
                "checksum": _sha256(blob),
                "loss": stats["loss"],
            },
            "paramsHash": self.trainer.params_hash(),
        }

    def apply_delta(self, message: dict) -> dict:
        assert self.trainer is not None
        shapes = [shape for _, shape in self.trainer.layers]
        blob = base64.b64decode(message.get("payload") or "")
        step = decode_sparse(blob, shapes)

        # `θ ← θ_start + step`, never `θ_local + step`: the local weights are
        # only evidence of the pseudogradient.
        base = self.start_params if self.start_params is not None else self.trainer.get_params()
        total = [np.asarray(a, dtype=np.float32) + np.asarray(b, dtype=np.float32) for a, b in zip(base, step)]
        self.trainer.set_params([value.astype(np.float32) for value in total])
        self.start_params = None
        return {"t": "applied", "paramsHash": self.trainer.params_hash(), "version": message.get("version")}

    def evaluate(self, message: dict) -> dict:
        assert self.trainer is not None
        if not self.data_path:
            raise ValueError("the worker was started without --data")
        text = read_shard(self.data_path, self.shard["start"], self.shard["end"])
        tokens = tokenize(text, eot=self.train_config.eot)
        sampling = make_batches(
            tokens,
            int(message.get("seqLen", self.train_config.seq_len)),
            int(message.get("batchSize", self.train_config.batch_size)),
            int(message.get("maxBatches", 4)),
            f"eval|{message.get('seed', '')}",
            0,
        )
        stats = self.trainer.evaluate(sampling)
        return {"t": "eval_result", **stats}

    def snapshot(self) -> dict:
        assert self.trainer is not None
        tensors = self.trainer.get_params()
        spec = self.trainer.tensor_spec()
        described = []
        offset = 0
        for entry, data in zip(spec, tensors):
            described.append(
                {
                    "name": entry["name"],
                    "shape": entry["shape"],
                    "offset": offset,
                    "bytes": int(np.asarray(data, dtype=np.float32).nbytes),
                }
            )
            offset += int(np.asarray(data, dtype=np.float32).nbytes)
        payload = tensor_bytes([(entry["name"], tuple(entry["shape"]), data) for entry, data in zip(spec, tensors)])
        return {
            "t": "snapshot_data",
            "tensors": described,
            "numel": sum(int(np.prod(entry["shape"])) for entry in spec),
            "payload": base64.b64encode(payload).decode("ascii"),
        }


def serve(config: ModelConfig, train: TrainConfig, data_path: str | None, seed: str) -> int:
    """The main loop: read a line, answer it, repeat until stdin closes."""
    worker = Worker(config, train, data_path)
    _log("info", "worker started; waiting for init")

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            _log("warn", "ignored a non-JSON line", line=line[:200])
            continue

        kind = message.get("t")
        reply_id = message.get("id")
        try:
            if kind == "load_params":
                reply = worker.load_params(message)
            elif kind == "round_start":
                reply = worker.round_start(message)
            elif kind == "apply_delta":
                reply = worker.apply_delta(message)
            elif kind == "eval":
                reply = worker.evaluate(message)
            elif kind == "snapshot":
                reply = worker.snapshot()
            elif kind == "set_shard":
                worker.set_shard(message)
                reply = {"t": "shard_set", "shard": worker.shard}
            elif kind == "ping":
                reply = {"t": "pong", "at": time.time()}
            elif kind == "shutdown":
                _emit({"t": "bye", "id": reply_id})
                return 0
            elif kind == "init":
                # The daemon picks the seed: every peer in a run must start from
                # exactly the same weights as the coordinator.
                boot_seed = str(message.get("seed", seed))
                worker.boot(boot_seed)
                reply = worker.ready_message(boot_seed)
            else:
                reply = {"t": "error", "message": f"unknown request {kind!r}"}
        except torch.cuda.OutOfMemoryError as error:
            torch.cuda.empty_cache()
            reply = {"t": "error", "message": f"out of memory: {error}", "fatal": False}
            _log("error", "out of memory", error=str(error))
        except Exception as error:  # noqa: BLE001 - one bad request must not kill the run
            reply = {"t": "error", "message": str(error), "fatal": False}
            _log("error", f"{kind} failed", error=str(error), trace=str(traceback.format_exc())[:2000])

        if reply_id is not None:
            reply["id"] = reply_id
        _emit(reply)

    return 0


def build_from_cli(config: ModelConfig, train: TrainConfig, data_path: str | None, seed: str) -> Worker:
    worker = Worker(config, train, data_path)
    worker.boot(seed)
    return worker


__all__ = ["serve", "Worker", "build_from_cli", "build_model", "struct"]
