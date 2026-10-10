"""Tiny TOML configuration helper.

A run has grown past the point where a twenty-flag command line is reviewable, so a run is described
by a file (see configs/) and the command line only overrides it. Keys are exactly the argparse dest
names, so `steps = 1200` in the file and `--steps 400` on the command line compose naturally, with
the command line winning.
"""
from __future__ import annotations

import tomllib
from pathlib import Path


def load_toml(path: str | Path) -> dict:
    """Read one TOML config file into a plain dict."""
    with open(path, "rb") as handle:
        return tomllib.load(handle)


def apply_config(parser, path: str | Path) -> dict:
    """Set `path`'s entries as parser defaults; explicit CLI arguments still win.

    Exits on an unknown key so a typo cannot be silently ignored, and prints the known keys on
    failure to make the fix obvious.
    """
    config = load_toml(path)
    known = {action.dest for action in parser._actions}
    unknown = sorted(set(config) - known)
    if unknown:
        raise SystemExit(
            "unknown key(s) in {}: {}\nknown keys: {}".format(
                path, ", ".join(unknown), ", ".join(sorted(known))
            )
        )
    parser.set_defaults(**config)
    return config
