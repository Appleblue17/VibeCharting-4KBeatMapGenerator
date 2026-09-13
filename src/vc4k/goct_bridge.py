"""Bridge to GOCT's reference implementation (Stage 0).

Two workarounds live here, both forced by running GOCT under a modern Python:

1. **Package name collision.** GOCT's top-level package is named `code`, which
   shadows the Python standard library `code` module. `torch` imports `pdb`,
   `pdb` imports `code`, and the shadowing turns that into an AttributeError.
   We pre-import the stdlib module and load GOCT's package under the alias
   `goct_code` instead.

2. **Hardcoded CUDA.** The model hardcodes `'cuda:0'`. Run
   `scripts/patch_goct_cpu.py` once (after any re-clone) to make the device
   read from `VC4K_DEVICE` (default `cpu`).

Set `VC4K_GOCT_ROOT` to override the location of the GOCT checkout.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

_DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "external" / "goct_ismir2023"
GOCT_ROOT = Path(os.environ.get("VC4K_GOCT_ROOT", _DEFAULT_ROOT))


def ensure_package():
    """Load GOCT's `code` package as `goct_code` and return it."""
    if "goct_code" in sys.modules:
        return sys.modules["goct_code"]

    # Import the stdlib module first so later `import code` calls get it.
    import code as _stdlib_code  # noqa: F401

    package_init = GOCT_ROOT / "code" / "__init__.py"
    if not package_init.exists():
        raise FileNotFoundError(
            f"GOCT checkout not found at {GOCT_ROOT}; set VC4K_GOCT_ROOT"
        )
    spec = importlib.util.spec_from_file_location(
        "goct_code",
        package_init,
        submodule_search_locations=[str(GOCT_ROOT / "code")],
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules["goct_code"] = module
    spec.loader.exec_module(module)
    return module


def load_model_class():
    """Return GOCT's encoder-decoder model class.

    This is the class named in `conf/model/finediffdecoderprelnbipast.yaml`,
    which is what the released `mel` checkpoint was trained with.
    """
    ensure_package()
    from goct_code.model.gorstconditionininput import (  # noqa: PLC0415
        GorstFineDiffInDecoderInput,
    )
    return GorstFineDiffInDecoderInput


def load_beat_encoder():
    """Return GOCT's two-beat token encoder class."""
    ensure_package()
    from goct_code.loader.beatencoder import TwoTwoEncoder  # noqa: PLC0415
    return TwoTwoEncoder
