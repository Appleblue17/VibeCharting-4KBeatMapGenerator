#!/usr/bin/env python3
"""Make GOCT's models device-configurable so they can run without CUDA.

GOCT hardcodes 'cuda:0' in each model definition. This script replaces those
references with a module-level device read from the VC4K_DEVICE environment
variable (default 'cpu'). It is idempotent.

Re-cloning external/goct_ismir2023 requires re-running this.

Usage:
    python3 scripts/patch_goct_cpu.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "external" / "goct_ismir2023" / "code" / "model"
MODELS = [
    MODEL_DIR / "gorstconditionininput.py",
    MODEL_DIR / "gorstconditionininputtiming.py",
]

MARKER = "_VC4K_DEVICE"
DEVICE_LINE = (
    'import os\n'
    '_VC4K_DEVICE = os.environ.get("VC4K_DEVICE", "cpu")\n'
)
REPLACEMENTS = [
    ("device='cuda:0'", "device=_VC4K_DEVICE"),
    (".to('cuda:0')", ".to(_VC4K_DEVICE)"),
]
ANCHOR = "import torch.nn as nn\n"


def patch(path: Path) -> bool:
    if not path.exists():
        print(f"not found: {path}")
        return False
    source = path.read_text(encoding="utf-8")
    if MARKER in source:
        print(f"already patched: {path.name}")
        return True
    if ANCHOR not in source:
        print(f"unexpected source (anchor missing): {path.name}")
        return False
    source = source.replace(ANCHOR, ANCHOR + DEVICE_LINE, 1)
    for old, new in REPLACEMENTS:
        if old not in source:
            print(f"unexpected source ({old!r} missing): {path.name}")
            return False
        source = source.replace(old, new)
    path.write_text(source, encoding="utf-8")
    print(f"patched {path.relative_to(ROOT)}")
    return True


def main() -> int:
    return 0 if all(patch(path) for path in MODELS) else 1


if __name__ == "__main__":
    sys.exit(main())
