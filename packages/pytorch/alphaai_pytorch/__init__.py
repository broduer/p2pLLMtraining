"""AlphaAI's PyTorch compute worker.

The AlphaAI daemon owns the network, the crypto and the round schedule. This
package owns the tensors: a decoder-only transformer, the inner AdamW loop, the
sparse int8 pseudogradient, and the stdio bridge that speaks to the daemon.

It never opens a socket. The wire protocol and the handshake live in
`packages/core`, and this package only follows the round contract in
`docs/PROTOCOL.md` §6 and §7.
"""

from .config import ModelConfig, PRESETS, preset
from .model import Transformer, build_model
from .sparse import params_hash, sparsify, decode_sparse, dense_of
from .trainer import DiLoCo

__all__ = [
    "ModelConfig",
    "PRESETS",
    "preset",
    "Transformer",
    "build_model",
    "params_hash",
    "sparsify",
    "decode_sparse",
    "dense_of",
    "DiLoCo",
]

__version__ = "0.1.0"
