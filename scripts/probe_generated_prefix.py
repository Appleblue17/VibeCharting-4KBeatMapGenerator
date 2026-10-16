"""Teacher-forced probe on the model's OWN generated chart.

The paradox: formal5's conditional on true prefixes is calibrated (pair share ~0.13), but
free-running it produces ~0.33 and alternates 0.57 of the time after a pair. This measures whether
the conditional on the model's own generated prefix is already pair-favouring -- i.e. whether the
loop is context-driven degeneration -- or whether it stays calibrated (which would point at the
generation path, not the model).

Re-tokenise a generated .osu, run the model teacher-forced over that sequence, and report the same
expected/counts as probe_state_bias.py. Compare with the true-prefix numbers and with the chart's
own (free-running) pair share.

Usage:
  python scripts/probe_generated_prefix.py ours=data/vc4k/out/formal5.pt --song 1412241_2911240 \
    --chart 'data/vc4k/cmp45/formal5-1412241_2911240-*.osu'
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from probe_state_bias import (  # noqa: E402
    category,
    entropy_meanmaxp,
    forward_state_logits,
    joint_probs,
    mean_ce,
    state_tables,
)
from onset_compare import load_model  # noqa: E402
from vc4k.dataset import whole_song_example  # noqa: E402
from vc4k.osu import load  # noqa: E402
from vc4k.samples import read_difficulty  # noqa: E402
from vc4k.timing import TimingSchedule  # noqa: E402
from vc4k.tokenizer import HEAD_POS_BASE  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoint", help="name=path")
    parser.add_argument("--song", required=True)
    parser.add_argument("--chart", nargs="+", required=True)
    parser.add_argument("--data", default="data/vc4k/samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--temperatures", default="0.7,1.0,1.6")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    import torch
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    temperatures = [float(x) for x in args.temperatures.split(",")]
    tuples, size, pair, left, right = state_tables()
    mel = np.load(Path(args.cache) / (args.song + ".npy"))
    difficulty = read_difficulty(Path(args.data) / args.song)

    name, path = args.checkpoint.split("=", 1)
    model, _, _, _, _ = load_model(path)
    model.to(device)
    print("{}  {}  state_head={}".format(name, path, model.state_head))

    for pattern in args.chart:
        for chart in sorted(glob.glob(pattern)):
            beatmap = load(chart)
            schedule = TimingSchedule.from_beatmap(beatmap)
            example = whole_song_example(beatmap, schedule, mel, difficulty=difficulty)
            logits, heads, states = forward_state_logits(model, example, device)
            is_pos = (heads[1:] >= HEAD_POS_BASE).cpu().numpy()
            previous = states[:-1].cpu().numpy()[is_pos]
            target = states[1:].cpu().numpy()[is_pos]
            prev_cat, tgt_cat = category(previous), category(target)
            prev_pair = (prev_cat == "L") | (prev_cat == "R")
            own_pair = pair[np.ravel_multi_index(target.T, (5, 5, 5, 5))].mean()
            print("\n== {}  pos rows {}  generated pair share {:.3f}  prev-pair rows {}".format(
                Path(chart).name, len(target), own_pair, int(prev_pair.sum())))
            logits_pos = logits[is_pos]
            target_tensor = torch.tensor(target, dtype=torch.long, device=logits.device)
            for temperature in temperatures:
                probabilities = joint_probs(model, logits_pos, tuples, temperature)
                opposite = np.zeros_like(probabilities, dtype=bool)
                opposite[prev_cat == "L"] = right
                opposite[prev_cat == "R"] = left
                exp_pair = float(probabilities[:, pair].sum(axis=1).mean())
                argmax_pair = float(pair[probabilities.argmax(axis=1)].mean())
                pair_opp = float((probabilities * opposite)[prev_pair].sum() /
                                 max(int(prev_pair.sum()), 1))
                single = float(probabilities[:, size == 1].sum(axis=1).mean())
                entropy, maxp = entropy_meanmaxp(probabilities)
                cross_entropy = mean_ce(model, logits_pos, target_tensor, temperature)
                print("   T {:4.1f}  exp pair% {:.3f}  argmax pair% {:.3f}  pair->opp {:.3f}"
                      "  single {:.3f}  maxp {:.3f}  Hjoint {:.3f}  CE {:.3f}".format(
                          temperature, exp_pair, argmax_pair, pair_opp, single,
                          float(maxp.mean()), float(entropy.mean()), cross_entropy))


if __name__ == "__main__":
    main()
