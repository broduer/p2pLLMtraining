"""`python -m alphaai_pytorch.cli` — the command the AlphaAI daemon spawns."""

from __future__ import annotations

import argparse
import sys

from .config import PRESETS, TrainConfig, preset
from .bridge import serve
from .selftest import run_selftest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="alphaai_pytorch",
        description="AlphaAI's PyTorch compute worker: DiLoCo inner steps, sparse int8 updates",
    )
    parser.add_argument("--model", default="llm-33m", help=f"one of {', '.join(sorted(PRESETS))}")
    parser.add_argument("--data", default=None, help="corpus file; the daemon assigns a byte range")
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--heads", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--lora", type=int, default=None, help="LoRA rank; 0 = full fine-tuning")
    parser.add_argument("--vocab", type=int, default=None)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, mps")
    parser.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    parser.add_argument("--inner-steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", default="alphaai-init")
    parser.add_argument("--selftest", action="store_true", help="run the checks and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = preset(
            args.model,
            layers=args.layers,
            d_model=args.d_model,
            heads=args.heads,
            seq_len=args.seq_len,
            lora=args.lora,
            vocab=args.vocab,
        )
    except ValueError as error:
        parser.error(str(error))
        return 2

    train = TrainConfig(
        lr_inner=args.lr,
        inner_steps=args.inner_steps,
        batch_size=args.batch_size,
        seq_len=config.seq_len,
        grad_clip=args.grad_clip,
        device=args.device,
        dtype=args.dtype,
    )

    if args.selftest:
        return run_selftest(config, args.data, device=args.device)

    try:
        return serve(config, train, args.data, args.seed)
    except KeyboardInterrupt:
        return 0
    except BrokenPipeError:
        return 1


if __name__ == "__main__":
    sys.exit(main())
