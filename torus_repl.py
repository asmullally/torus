#!/usr/bin/env python3
"""Launcher wrapper for the TORUS v3 Interactive Local GPU REPL (`torus.repl`)."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if _SRC.exists() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from torus.repl import main

if __name__ == "__main__":
    main()
