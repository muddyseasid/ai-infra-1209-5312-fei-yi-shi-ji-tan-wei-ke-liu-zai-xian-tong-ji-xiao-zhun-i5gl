"""Pytest bootstrap: make the src/ layout importable without PYTHONPATH.

The project is a zero-dependency stdlib package laid out under ``src/``; the
documented unittest invocation sets ``PYTHONPATH=src``.  This conftest keeps
``pytest`` working from the repository root as well (and for any injected
test modules that import ``craft_fair_rank``).
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent / "src"
if SRC.is_dir() and str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
