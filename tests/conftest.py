"""Pytest bootstrap: make the `src` layout importable.

The harness lives in the `evidencequest` package under `src/`, so the tests
need `src/` on `sys.path` when the package has not been installed.
"""

import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
