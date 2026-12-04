"""Make `alphaai_pytorch` importable from a pytest run started at the repository root.

`pytest packages/pytorch/tests` inserts this file's directory (not its parent) on
`sys.path` through rootdir detection, so without this the package is only
importable when pytest is run from `packages/pytorch` itself.
"""

from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))
