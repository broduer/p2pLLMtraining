"""Unit tests for the compute plane.

Run with ``python -m pytest packages/pytorch/tests -q`` from the repository root
(``conftest.py`` in ``packages/pytorch`` puts the package on ``sys.path``), or
with ``python -m unittest packages/pytorch/tests/test_alphaai_pytorch.py``.
"""

from __future__ import annotations

import unittest

import numpy as np

from alphaai_pytorch import selftest
from alphaai_pytorch.config import preset
from alphaai_pytorch.sparse import params_hash
from alphaai_pytorch.trainer import init_model


class AlphaAIPytorchTests(unittest.TestCase):
    """The worker's own checks, run as part of the Python suite."""

    def test_selftest_passes(self) -> None:
        config = preset("llm-33m", layers=2, d_model=64, heads=4, seq_len=32)
        self.assertEqual(selftest.run_selftest(config), 0)

    def test_initialisation_is_deterministic(self) -> None:
        config = preset("llm-33m", layers=2, d_model=64, heads=4, seq_len=32)
        first = init_model(config, "pytest-determinism")
        second = init_model(config, "pytest-determinism")
        for a, b in zip(first.parameters(), second.parameters()):
            self.assertTrue(np.array_equal(a.detach().numpy(), b.detach().numpy()))

    def test_canonical_hash_is_sensitive_to_the_values(self) -> None:
        config = preset("llm-33m", layers=2, d_model=64, heads=4, seq_len=32)
        model = init_model(config, "pytest-hash")
        layers = [(name, tuple(param.shape)) for name, param in model.named_parameters()]
        params = [param.detach().numpy().astype(np.float32) for param in model.parameters()]
        before = params_hash(list(zip([n for n, _ in layers], [s for _, s in layers], params)))
        changed = [value.copy() for value in params]
        changed[0].reshape(-1)[0] += 0.5
        after = params_hash(list(zip([n for n, _ in layers], [s for _, s in layers], changed)))
        self.assertNotEqual(before, after)


if __name__ == "__main__":
    unittest.main(verbosity=2)
