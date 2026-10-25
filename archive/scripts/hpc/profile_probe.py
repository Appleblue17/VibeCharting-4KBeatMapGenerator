"""Measure how well a checkpoint predicts the v4a windowed plan profile.

For each held-out chart: build the whole-song example (with its human profile target), encode the
mel, predict the per-window profile from the pooled encoder memory, and compare. Prints per-channel
Pearson r and MAE against the human profile, pooled over every window of every chart. This is the
debug gate for "is the plan actually learned from the audio?".

    python scripts/hpc/profile_probe.py --ckpt data/vc4k/out/v4a_plan.pt --count 20
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import random

from vc4k.audio import log_mel_for_song
from vc4k.dataset import whole_song_example
from vc4k.osu import load
from vc4k.samples import find_charts, parse_stem_strides, read_difficulty
from vc4k.timing import TimingSchedule, has_sane_timing
from vc4k.model import load_state
from vc4k.train import build_model

CHANNELS = ("rows/bar", "cells/row", "hold frac")


def load_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint.get("config", {})
    state = checkpoint["state_dict"]
    model = build_model(
        d_model=config.get("d_model", 64),
        nhead=4,
        enc_layers=config.get("layers", 2),
        dec_layers=config.get("layers", 2),
        conv_stride=config.get("conv_stride", 4),
        stem_strides=parse_stem_strides(config.get("stem_strides")),
        dropout=0.0,
        attention=config.get("attention", "banded"),
        max_bars=state["bar_pos.weight"].shape[0],
        max_audio_tokens=config.get("max_audio_tokens", 16384),
        max_tokens=config.get("max_tokens", 16384),
        difficulty_in_decoder=config.get("difficulty_in_decoder", True),
        head_mode="single" if "head_out.weight" in state else "factored",
        state_head="joint" if "state_joint_out.weight" in state else "independent",
        use_summaries=config.get("use_summaries", True),
        time_embed=config.get("time_embed", "dec_bar_pos.weight" in state),
        model_version=config.get("model_version", "v1"),
        cross_band=config.get("cross_band", 32),
        rope=config.get("rope", False),
        plan_window_bars=config.get("plan_window_bars", 0),
        plan_inject=config.get("plan_inject", "hidden"),
    )
    load_state(model, state)
    model.to(device)
    model.eval()
    return model, config


def mel_for(folder, audio, schedule, cache):
    path = cache / (folder.name + ".npy")
    if path.exists():
        return np.load(path)
    mel, _ = log_mel_for_song(audio, schedule)
    np.save(path, mel)
    return mel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--data", default="data/vc4k/samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--exclude-sets", default="")
    args = parser.parse_args()

    model, config = load_model(args.ckpt, args.device)
    window = int(config.get("plan_window_bars", 0))
    if window <= 0:
        raise SystemExit("checkpoint has no plan head (plan_window_bars=0)")
    excluded = {s.strip() for s in args.exclude_sets.split(",") if s.strip()}

    charts = [c for c in find_charts(Path(args.data)) if c[1].stat().st_size > 0]
    charts = [c for c in charts if not excluded or str(c[0]).split("_")[0] not in excluded]
    random.Random(0).shuffle(charts)
    predicted, target = [], []
    used = 0
    for folder, osu_path, audio in charts:
        if used >= args.count:
            break
        try:
            beatmap = load(osu_path)
            schedule = TimingSchedule.from_beatmap(beatmap)
            if not has_sane_timing(schedule):
                continue
            mel = mel_for(folder, audio, schedule, Path(args.cache))
            example = whole_song_example(
                beatmap, schedule, mel, difficulty=read_difficulty(folder),
                plan_window_bars=window,
            )
            if not example.plan_profile:
                continue
            mel_tensor = torch.tensor(example.mel[None], dtype=torch.float32, device=args.device)
            difficulty = torch.tensor([[example.difficulty]], dtype=torch.float32,
                                      device=args.device)
            with torch.no_grad():
                memory = model.encode(
                    mel_tensor, difficulty, enc_band=config.get("enc_band", 64),
                    meter=example.meter, bar_slots=example.bar_slots,
                )
                plan = model.predict_plan(memory, example.bar_slots)
            if plan is None:
                continue
            plan = plan[0].float().cpu().numpy()
            truth = np.asarray(example.plan_profile, dtype=np.float32)
            count = min(len(plan), len(truth))
            predicted.append(plan[:count])
            target.append(truth[:count])
            used += 1
        except Exception as error:                       # one bad chart must not kill the probe
            print("  skip {}: {}".format(folder.name, str(error)[:100]))
            continue

    if not predicted:
        raise SystemExit("no charts produced a plan profile")
    predicted = np.concatenate(predicted, axis=0)
    target = np.concatenate(target, axis=0)
    print("charts", used, "windows", len(predicted), "plan_window_bars", window)
    for index, name in enumerate(CHANNELS):
        pred = predicted[:, index]
        true = target[:, index]
        if pred.std() < 1e-6 or true.std() < 1e-6:
            correlation = float("nan")
        else:
            correlation = float(np.corrcoef(pred, true)[0, 1])
        mae = float(np.abs(pred - true).mean())
        print("  {:10s}  r {:+.3f}  mae {:.4f}  pred mean {:.3f}  true mean {:.3f}".format(
            name, correlation, mae, float(pred.mean()), float(true.mean())))
    print("mean |error| over all channels {:.4f}".format(
        float(np.abs(predicted - target).mean())))


if __name__ == "__main__":
    main()
