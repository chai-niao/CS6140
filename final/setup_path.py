"""Make the Update 1 and Update 2 modules importable from final/.

Import this module before any project import:

    import setup_path  # noqa: F401
    from data import load_convs
"""
from __future__ import annotations

import sys
from pathlib import Path

FINAL_DIR = Path(__file__).resolve().parent
UPDATE2_DIR = FINAL_DIR.parent / "update2"
UPDATE1_DIR = FINAL_DIR.parent / "update1"

for d in (UPDATE2_DIR, UPDATE1_DIR):  # update2 first: its setup_path adds update1 as well
    if str(d) not in sys.path:
        sys.path.insert(1, str(d))
