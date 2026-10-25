"""Validate the fine-tune configs: build the model and strict-load the v3 checkpoint."""
import sys
import tomllib

import torch

sys.path.insert(0, "src")
from vc4k.model import load_state
from vc4k.samples import parse_stem_strides
from vc4k.train import build_model


def check(path):
    with open(path, "rb") as handle:
        config = tomllib.load(handle)
    model = build_model(
        d_model=config["d_model"], nhead=4,
        enc_layers=config["layers"], dec_layers=config["layers"],
        conv_stride=config["conv_stride"],
        stem_strides=parse_stem_strides(config["stem_strides"]),
        dropout=config["dropout"], attention="banded",
        max_bars=1024, max_audio_tokens=16384, max_tokens=16384,
        difficulty_in_decoder=config["difficulty_in_decoder"],
        head_mode="factored", state_head="joint", use_summaries=False,
        time_embed=config["time_embed"], model_version="v2",
        cross_band=config["cross_band"], rope=config["rope"],
    )
    checkpoint = torch.load(config["init_from"], map_location="cpu")
    load_state(model, checkpoint["state_dict"])
    print(path, "params", sum(p.numel() for p in model.parameters()), "load ok",
          "reweight", config["difficulty_reweight_rate"])


check("configs/ft_v3.toml")
check("configs/ft_v3_rw10.toml")
