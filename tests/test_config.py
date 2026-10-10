from pathlib import Path

import argparse
import pytest

from vc4k.config import apply_config, load_toml


def make_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--cached-only", action="store_true")
    return parser


def test_apply_config_sets_defaults_and_the_cli_wins(tmp_path):
    config = tmp_path / "run.toml"
    config.write_text('steps = 7\nlr = 0.5\ncached_only = true\n', encoding="utf-8")
    parser = make_parser()

    apply_config(parser, config)
    args = parser.parse_args(["--steps", "3"])

    assert args.steps == 3          # explicit CLI flag wins over the file
    assert args.lr == 0.5           # file value becomes the default
    assert args.cached_only is True


def test_apply_config_rejects_unknown_keys(tmp_path):
    config = tmp_path / "run.toml"
    config.write_text('stepps = 7\n', encoding="utf-8")

    with pytest.raises(SystemExit):
        apply_config(make_parser(), config)


def test_shipped_configs_are_valid_toml():
    root = Path(__file__).resolve().parent.parent / "configs"
    paths = sorted(root.glob("*.toml"))
    assert paths, "no configs found"
    for path in paths:
        assert load_toml(path), path
