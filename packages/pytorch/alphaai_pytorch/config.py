"""Model presets and the run-time configuration of one worker."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict


@dataclass(frozen=True)
class ModelConfig:
    """The shape of the transformer. Every peer in a run pins the same one."""

    vocab: int = 260  # byte-level tokens + 4 specials
    layers: int = 6
    d_model: int = 384
    heads: int = 6
    seq_len: int = 512
    lora: int = 0  # 0 = full fine-tuning, >0 = LoRA rank

    @property
    def head_dim(self) -> int:
        if self.d_model % self.heads != 0:
            raise ValueError(f"d_model {self.d_model} is not divisible by heads {self.heads}")
        return self.d_model // self.heads

    @property
    def hidden(self) -> int:
        """SwiGLU hidden width, ~8/3 d_model rounded up to 64."""
        raw = int(round(8 * self.d_model / 3))
        return (raw + 63) // 64 * 64

    def as_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, ModelConfig] = {
    "llm-33m": ModelConfig(layers=6, d_model=384, heads=6, seq_len=512),
    "llm-124m": ModelConfig(layers=12, d_model=768, heads=12, seq_len=1024),
    "llm-350m": ModelConfig(layers=24, d_model=1024, heads=16, seq_len=1024),
    "llm-1b": ModelConfig(layers=24, d_model=2048, heads=16, seq_len=2048),
}


def preset(name: str, **overrides) -> ModelConfig:
    """A named preset with optional overrides (`--layers`, `--d-model`, ...)."""
    base = PRESETS.get(name)
    if base is None:
        raise ValueError(f"unknown model preset {name!r}; choose one of {sorted(PRESETS)}")
    values = base.as_dict()
    for key, value in overrides.items():
        if value is not None:
            if key not in values:
                raise ValueError(f"unknown model setting {key!r}")
            values[key] = value
    return ModelConfig(**values)


@dataclass
class TrainConfig:
    """Everything the daemon may ask the worker to do."""

    lr_inner: float = 6e-4
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    inner_steps: int = 40
    batch_size: int = 8
    seq_len: int = 512
    top_k: float = 0.02
    device: str = "auto"
    dtype: str = "auto"  # "bf16" | "fp16" | "fp32"
    eot: int = 256
    seed: int = 0
    extra: dict = field(default_factory=dict)


def resolve_device(wanted: str) -> str:
    """`auto` prefers CUDA, then MPS, then CPU. Never fails."""
    import torch

    if wanted != "auto":
        return wanted
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(wanted: str, device: str) -> "torch.dtype | None":
    """
    `auto` uses bf16 on CUDA, fp32 on CPU and MPS.

    A CPU bf16 path exists on paper but is slow and poorly supported in older
    kernels, so the default stays fp32 while autocast is opt-in with `--bf16`.
    """
    import torch

    if wanted == "bf16":
        return torch.bfloat16
    if wanted == "fp16":
        return torch.float16
    if wanted == "fp32":
        return None
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return None
