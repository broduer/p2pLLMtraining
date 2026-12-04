"""The inner loop, the pseudogradient and the outer step application."""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from .config import ModelConfig, TrainConfig, resolve_device, resolve_dtype
from .model import Transformer, build_model
from .sparse import params_hash


class DiLoCo:
    """
    One peer's local trainer.

    Inner steps are AdamW on this peer's own batches. The pseudogradient is
    `θ_start − θ_local` (the same sign as `docs/PROTOCOL.md` §8), and applying
    the coordinator's step is a plain addition, so every peer reconstructs the
    same weights from the same broadcast.
    """

    def __init__(self, model: Transformer, train: TrainConfig, device: str | None = None) -> None:
        self.config: ModelConfig = model.config
        self.train_config = train
        self.device = torch.device(resolve_device(device or train.device))
        self.dtype = resolve_dtype(train.dtype, str(self.device))
        self.model = model.to(self.device)
        self.layers = [(name, tuple(param.shape)) for name, param in self.model.named_parameters() if param.requires_grad]
        self.optimizer = torch.optim.AdamW(
            [param for param in self.model.parameters() if param.requires_grad],
            lr=train.lr_inner,
            betas=(train.beta1, train.beta2),
            eps=train.eps,
            weight_decay=train.weight_decay,
        )

    # ── parameters ──────────────────────────────────────────────────

    def get_params(self) -> list["np.ndarray"]:
        """The trainable parameters as flat 1-D f32 arrays, in canonical order."""
        return [
            param.detach().to("cpu", torch.float32).numpy().astype(np.float32).reshape(-1)
            for _, param in self.model.named_parameters()
            if param.requires_grad
        ]

    def set_params(self, tensors: list["np.ndarray"]) -> None:
        expected = self.layers
        if len(tensors) != len(expected):
            raise ValueError(f"the run has {len(expected)} tensors, the worker got {len(tensors)}")
        with torch.no_grad():
            for (name, shape), data, (_, param) in zip(
                expected,
                tensors,
                [(name, param) for name, param in self.model.named_parameters() if param.requires_grad],
            ):
                flat = np.asarray(data, dtype=np.float32).reshape(-1)
                if flat.size != int(np.prod(shape)):
                    raise ValueError(f"tensor {name} has {flat.size} values, expected {shape}")
                param.copy_(torch.from_numpy(flat.reshape(shape)).to(self.device))

    def params_hash(self) -> str:
        tensors = [
            (
                name,
                shape,
                param.detach().to("cpu", torch.float32).numpy().astype(np.float32).reshape(shape),
            )
            for (name, shape), param in zip(
                self.layers,
                [param for _, param in self.model.named_parameters() if param.requires_grad],
            )
        ]
        return params_hash(tensors)

    def tensor_spec(self) -> list[dict]:
        return [{"name": name, "shape": list(shape)} for name, shape in self.layers]

    # ── local work ──────────────────────────────────────────────────

    def inner_steps(self, batches: list[tuple["np.ndarray", "np.ndarray"]], steps: int, lr: float) -> dict:
        began = time.time()
        self.model.train()
        losses: list[float] = []
        tokens = 0
        samples = 0
        micro = max(1, self.train_config.batch_size)

        for index in range(max(1, steps)):
            x_np, y_np = batches[index % len(batches)]
            x = torch.from_numpy(x_np).to(self.device)
            y = torch.from_numpy(y_np).to(self.device)

            # A local step decays a little toward the end of the round, exactly
            # as the reference trainer does.
            progress = 1.0 if steps <= 1 else index / (steps - 1)
            for group in self.optimizer.param_groups:
                group["lr"] = lr * (1.0 - progress * 0.4)

            self.optimizer.zero_grad(set_to_none=True)
            loss = self._loss_with_oom_retry(x, y, micro)
            if not torch.isfinite(loss):
                raise RuntimeError("the loss is not finite; refusing to step")
            loss.backward()
            if self.train_config.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad],
                    self.train_config.grad_clip,
                )
            self.optimizer.step()

            losses.append(float(loss.detach().cpu()))
            samples += int(x.shape[0])
            tokens += int(x.numel())

        return {
            "loss": float(np.mean(losses)) if losses else float("nan"),
            "tokens": tokens,
            "samples": samples,
            "steps": max(1, steps),
            "timeMs": int((time.time() - began) * 1000),
        }

    def _loss_with_oom_retry(self, x: torch.Tensor, y: torch.Tensor, micro: int) -> torch.Tensor:
        """Split a batch and halve it on a CUDA OOM instead of dying."""
        try:
            return self._batch_loss(x, y, micro)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            self.model.layers  # keep the model alive across the retry
            return self._batch_loss(x, y, max(1, micro // 2))

    def _batch_loss(self, x: torch.Tensor, y: torch.Tensor, micro: int) -> torch.Tensor:
        total = 0.0
        pieces = 0
        for start in range(0, x.shape[0], max(1, micro)):
            piece_x = x[start : start + micro]
            piece_y = y[start : start + micro]
            if self.dtype is not None:
                with torch.autocast(device_type=str(self.device).split(":")[0], dtype=self.dtype):
                    loss = self.model.loss(piece_x, piece_y)
            else:
                loss = self.model.loss(piece_x, piece_y)
            total = total + loss
            pieces += 1
        return total / max(1, pieces)

    def evaluate(self, batches: list[tuple["np.ndarray", "np.ndarray"]]) -> dict:
        self.model.eval()
        losses: list[float] = []
        samples = 0
        tokens = 0
        with torch.no_grad():
            for x_np, y_np in batches:
                x = torch.from_numpy(x_np).to(self.device)
                y = torch.from_numpy(y_np).to(self.device)
                losses.append(float(self.model.loss(x, y).detach().cpu()))
                samples += int(x.shape[0])
                tokens += int(x.numel())
        self.model.train()
        return {
            "loss": float(np.mean(losses)) if losses else float("nan"),
            "samples": samples,
            "tokens": tokens,
        }

    # ── the outer step ──────────────────────────────────────────────

    def pseudogradient(self, start: list["np.ndarray"]) -> list["np.ndarray"]:
        current = self.get_params()
        return [(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)).astype(np.float32) for a, b in zip(start, current)]

    def apply_step(self, step: list["np.ndarray"]) -> None:
        """`θ ← θ + step`, accepting flat or shaped tensors from the wire."""
        current = self.get_params()
        if len(current) != len(step):
            raise ValueError(f"{len(step)} step tensors for {len(current)} parameters")
        total = []
        for value, delta in zip(current, step):
            flat = np.asarray(delta, dtype=np.float32).reshape(-1)
            if flat.size != value.size:
                raise ValueError(f"a step tensor has {flat.size} values, expected {value.size}")
            total.append((value + flat).astype(np.float32))
        self.set_params(total)


def init_model(config: ModelConfig, seed: str, device: str = "auto") -> Transformer:
    """Deterministic initialisation: every peer in a run starts from the same weights."""
    torch.manual_seed(int.from_bytes(__import__("hashlib").sha256(seed.encode()).digest()[:8], "big"))
    np.random.seed(0)
    model = build_model(config)
    return model


def lr_after_decay(lr: float, index: int, steps: int, decay: float = 0.4) -> float:
    if steps <= 1:
        return lr
    progress = index / (steps - 1)
    return lr * (1.0 - progress * (1.0 - decay))


def perplexity(loss: float) -> float:
    return float(math.exp(min(20.0, loss)))
