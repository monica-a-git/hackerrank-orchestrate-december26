"""Ensure code/ directory is on sys.path during pytest runs."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = str(Path(__file__).resolve().parents[1])
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)
