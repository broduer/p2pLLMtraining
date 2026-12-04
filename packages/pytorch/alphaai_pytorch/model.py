"""A decoder-only transformer: RMSNorm, RoPE, causal attention, SwiGLU.

Deliberately conventional. The model has no AlphaAI-specific parts: it must be a
model its owner can inspect, export and resize, and it must reproduce the same
weights as the canonical parameter hash.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        return self.weight * x * torch.rsqrt(variance + self.eps)


class RoPE:
    """Rotary position embeddings, half-split layout (GPT-NeoX style)."""

    def __init__(self, head_dim: int, seq_len: int, base: float = 10_000.0) -> None:
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv)
        self.cos = freqs.cos()
        self.sin = freqs.sin()

    def rotate(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, heads, time, head_dim]
        length = x.shape[-2]
        cos = self.cos[:length].to(x.device).unsqueeze(0).unsqueeze(0).to(x.dtype)
        sin = self.sin[:length].to(x.device).unsqueeze(0).unsqueeze(0).to(x.dtype)
        half = x.shape[-1] // 2
        left, right = x[..., :half], x[..., half:]
        return torch.cat((left * cos - right * sin, left * sin + right * cos), dim=-1)


class LoRALinear(nn.Module):
    """
    A frozen base projection with a low-rank update.

    This is the cheap fine-tuning path: a volunteer can train an adapter on a
    machine that cannot hold a full optimizer state for the base model.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.scale = alpha / max(1, rank)
        self.a = nn.Parameter(torch.randn(rank, base.in_features) * 0.01)
        self.b = nn.Parameter(torch.zeros(base.out_features, rank))
        self.out_features = base.out_features
        self.in_features = base.in_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + ((x @ self.a.t()) @ self.b.t()) * self.scale


def _linear(dim_in: int, dim_out: int, rank: int) -> nn.Linear | LoRALinear:
    base = nn.Linear(dim_in, dim_out, bias=False)
    return LoRALinear(base, rank) if rank > 0 else base


class Attention(nn.Module):
    def __init__(self, config: ModelConfig, rope: RoPE) -> None:
        super().__init__()
        self.heads = config.heads
        self.head_dim = config.head_dim
        self.qkv = _linear(config.d_model, 3 * config.d_model, 0)
        self.out = _linear(config.d_model, config.d_model, config.lora)
        self.rope = rope
        if config.lora > 0:
            self.qkv = LoRALinear(self.qkv, config.lora)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        q, k, v = self.qkv(x).split(dim, dim=2)
        shape = (batch, length, self.heads, self.head_dim)
        q = q.view(shape).transpose(1, 2)
        k = k.view(shape).transpose(1, 2)
        v = v.view(shape).transpose(1, 2)
        q = self.rope.rotate(q)
        k = self.rope.rotate(k)

        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        y = y.transpose(1, 2).contiguous().view(batch, length, dim)
        return self.out(y)


class SwiGLU(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.gate = _linear(config.d_model, config.hidden, config.lora)
        self.up = _linear(config.d_model, config.hidden, config.lora)
        self.down = _linear(config.hidden, config.d_model, config.lora)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, config: ModelConfig, rope: RoPE) -> None:
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn = Attention(config, rope)
        self.norm2 = RMSNorm(config.d_model)
        self.mlp = SwiGLU(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class Transformer(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        rope = RoPE(config.head_dim, config.seq_len)
        self.embed = nn.Embedding(config.vocab, config.d_model)
        self.blocks = nn.ModuleList(Block(config, rope) for _ in range(config.layers))
        self.norm = RMSNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab, bias=False)
        self.head.weight = self.embed.weight  # tied embeddings
        self.apply(self._init)

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, LoRALinear):
            nn.init.normal_(module.a, mean=0.0, std=0.01)
            nn.init.zeros_(module.b)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        length = tokens.shape[1]
        if length > self.config.seq_len:
            raise ValueError(f"sequence {length} is longer than the {self.config.seq_len} limit")
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.head(x)

    def loss(self, tokens: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Each window predicts exactly the token after it, so only the last
        # position's logits take part in the loss.
        logits = self.forward(tokens)[:, -1, :]
        return F.cross_entropy(logits, targets.reshape(-1))


def build_model(config: ModelConfig) -> Transformer:
    return Transformer(config)


def param_count(model: Transformer) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def linear_layers(config: ModelConfig) -> int:
    """Sanity check that the preset produces a sane width."""
    return max(1, int(math.ceil(config.hidden / 64)))
