"""Teacher-forced probe of the state head's pair-chord preference and predictive sharpness.

Question: is v2's over-used "12 chord - 34 chord" alternation a genuine bias in the model's
predictive distribution (so temperature only flattens it), and is the over-use a *sharpening /
over-confidence* effect?

With a true prefix we read the model's state distribution at every POS row and report, per
temperature:
  exp pair%     mean model P(row is a {0,1} or {2,3} chord);
  argmax pair%  share of rows whose most likely state is such a chord;
  pair->opp     mean model P(opposite pair) on rows whose true previous row is one of the pairs;
  size mix      mean model probability of 0..4 active columns;
  maxp          mean maximum joint-state probability (sharpness);
  Hjoint        mean entropy of the full 5^4 joint-state distribution, in nats (sharpness);
  CE            mean cross-entropy of the true joint state, in nats (teacher-forced loss).
Entropy and CE are read off the same 5^4 joint for the joint and independent heads, so the two are
comparable.

The calibration block scans a temperature grid and reports the T* that minimises held-out CE. If
T* > 1 the softmax is over-confident: the model is sharper than the data, the signature of
over-fitting / over-sharpening. If T* ~ 1 the per-step distribution is calibrated and any loop is a
free-running (self-conditioning) effect instead.

The same quantities are computed from the true states (data) for calibration.

Usage:
  python scripts/probe_state_bias.py ours=data/vc4k/out/formal5.pt --charts 4 --limit 10000 \
    --top-n 10000 --rank-by playcount --device cuda
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch  # noqa: E402

from onset_compare import load_model, val_folders  # noqa: E402
from vc4k.dataset import whole_song_example  # noqa: E402
from vc4k.model import (  # noqa: E402
    COLUMNS,
    STATE_CLASSES,
    joint_state_index_tensor,
    joint_state_tuple,
)
from vc4k.osu import load  # noqa: E402
from vc4k.samples import read_difficulty  # noqa: E402
from vc4k.timing import TimingSchedule  # noqa: E402
from vc4k.tokenizer import HEAD_POS_BASE  # noqa: E402

PAIR_LEFT = np.array([1, 1, 0, 0])
PAIR_RIGHT = np.array([0, 0, 1, 1])


def state_tables():
    count = STATE_CLASSES ** COLUMNS
    tuples = np.array([joint_state_tuple(index) for index in range(count)], dtype=np.int64)
    size = (tuples != 0).sum(axis=1)
    pair = np.zeros(count, dtype=bool)
    for index, row in enumerate(tuples):
        columns = [c for c in range(COLUMNS) if row[c] != 0]
        pair[index] = columns == [0, 1] or columns == [2, 3]
    left = np.all(tuples == PAIR_LEFT, axis=1)
    right = np.all(tuples == PAIR_RIGHT, axis=1)
    return tuples, size, pair, left, right


def category(states):
    """L / R / S / M for a (N, 4) array of state tuples (active columns, taps and holds alike)."""
    active = states != 0
    left = active[:, 0] & active[:, 1] & ~active[:, 2] & ~active[:, 3]
    right = active[:, 2] & active[:, 3] & ~active[:, 0] & ~active[:, 1]
    out = np.full(len(states), "M", dtype="<U1")
    out[(active.sum(axis=1) == 1)] = "S"
    out = np.where(left, "L", out)
    out = np.where(right, "R", out)
    return out


def forward_state_logits(model, example, device):
    mel = torch.tensor(example.mel[None], dtype=torch.float32, device=device)
    heads = torch.tensor(example.head_ids, dtype=torch.long, device=device)
    states = torch.tensor(example.state_ids, dtype=torch.long, device=device)
    difficulty = torch.tensor([[example.difficulty]], dtype=torch.float32, device=device)
    with torch.no_grad():
        out = model(mel, heads[:-1][None], states[:-1][None], difficulty,
                    meter=example.meter, bar_slots=example.bar_slots)
    return out[2][0], heads, states


def joint_probs(model, logits, tuples, temperature):
    """[n, 625] probability of each joint state, from either head, at the given temperature."""
    if model.state_head == "joint":
        return torch.softmax(logits.float() / temperature, dim=-1).cpu().numpy()
    per_column = torch.softmax(logits.float() / temperature, dim=-1).cpu().numpy()
    probabilities = np.ones((per_column.shape[0], len(tuples)), dtype=np.float64)
    for column in range(COLUMNS):
        probabilities *= per_column[:, column, :][:, tuples[:, column]]
    return probabilities


def joint_logprob(model, logits, targets, temperature):
    """Per-row log P(true joint state) in nats. Targets are [n, 4] long on logits.device."""
    if model.state_head == "joint":
        logp = torch.log_softmax(logits.float() / temperature, dim=-1)
        index = joint_state_index_tensor(targets)
        return logp.gather(1, index.unsqueeze(1)).squeeze(1)
    logp = torch.log_softmax(logits.float() / temperature, dim=-1)  # [n, 4, 5]
    return logp.gather(2, targets.unsqueeze(-1)).squeeze(-1).sum(dim=-1)


def mean_ce(model, logits, targets, temperature, chunk=16384):
    """Mean teacher-forced cross-entropy (nats) of the true joint state."""
    total, rows = 0.0, int(logits.shape[0])
    for start in range(0, rows, chunk):
        logp = joint_logprob(model, logits[start:start + chunk],
                             targets[start:start + chunk], temperature)
        total += float((-logp).sum().item())
    return total / max(rows, 1)


def entropy_meanmaxp(probabilities):
    """Per-row joint entropy (nats) and maximum probability, from an [n, 625] array."""
    p = np.clip(probabilities.astype(np.float64), 1e-300, None)
    return -(p * np.log(p)).sum(axis=1), p.max(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("checkpoints", nargs="+", help="name=path pairs")
    parser.add_argument("--charts", type=int, default=4)
    parser.add_argument("--limit", type=int, default=10000)
    parser.add_argument("--top-n", type=int, default=10000)
    parser.add_argument("--rank-by", default="playcount")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", default="data/vc4k/samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--temperatures", default="0.5,0.7,1.0,1.3,1.6,2.0")
    parser.add_argument("--calib-max", type=float, default=2.0,
                        help="scan temperatures up to this value for the calibration optimum")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    temperatures = [float(x) for x in args.temperatures.split(",")]
    tuples, size, pair, left, right = state_tables()
    folders = val_folders(args.charts, args.limit, args.seed, top_n=args.top_n,
                          rank_by=args.rank_by)

    examples = []
    for folder in folders:
        try:
            beatmap = load(sorted(folder.glob("*.osu"))[0])
            schedule = TimingSchedule.from_beatmap(beatmap)
            mel = np.load(Path(args.cache) / (folder.name + ".npy"))
            examples.append(whole_song_example(
                beatmap, schedule, mel, difficulty=read_difficulty(folder)))
        except Exception as error:
            print("  skip", folder.name, str(error)[:80])
    print("charts {}".format(len(examples)))

    # Data-side calibration on the same rows.
    data_rows = data_pair = data_prev_pair = data_opposite = 0
    data_targets = []
    for example in examples:
        states = np.array(example.state_ids)
        heads = np.array(example.head_ids)
        is_pos = heads[1:] >= HEAD_POS_BASE
        previous = states[:-1][is_pos]
        target = states[1:][is_pos]
        data_rows += len(target)
        data_pair += int(pair[np.ravel_multi_index(target.T, (STATE_CLASSES,) * COLUMNS)].sum())
        prev_cat = category(previous)
        tgt_cat = category(target)
        data_prev_pair += int(((prev_cat == "L") | (prev_cat == "R")).sum())
        data_opposite += int(((prev_cat == "L") & (tgt_cat == "R")).sum()
                             + ((prev_cat == "R") & (tgt_cat == "L")).sum())
        data_targets.append(target)
    counts = np.bincount(
        np.ravel_multi_index(np.concatenate(data_targets).T, (STATE_CLASSES,) * COLUMNS),
        minlength=len(tuples))
    data_distribution = counts / max(counts.sum(), 1)
    data_entropy = float(-(data_distribution[data_distribution > 0]
                           * np.log(data_distribution[data_distribution > 0])).sum())
    print("DATA  pos rows {}  pair share {:.3f}  P(opposite | previous pair) {:.3f}"
          "  target joint entropy {:.3f}".format(
              data_rows, data_pair / max(data_rows, 1),
              data_opposite / max(data_prev_pair, 1), data_entropy))

    for spec in args.checkpoints:
        name, path = spec.split("=", 1)
        model, _, _, _, _ = load_model(path)
        model.to(device)
        print("\n{}  {}  state_head={}".format(name, path, model.state_head))
        logits_parts, target_parts, previous_parts = [], [], []
        for example in examples:
            logits, heads, states = forward_state_logits(model, example, device)
            is_pos = heads[1:] >= HEAD_POS_BASE
            logits_parts.append(logits[is_pos])
            target_parts.append(states[1:][is_pos])
            previous_parts.append(states[:-1][is_pos])
        logits_all = torch.cat(logits_parts)
        target_all = torch.cat(target_parts).to(device)
        previous = torch.cat(previous_parts).cpu().numpy()
        prev_cat = category(previous)
        prev_pair = (prev_cat == "L") | (prev_cat == "R")
        rows = int(logits_all.shape[0])
        for temperature in temperatures:
            probabilities = joint_probs(model, logits_all, tuples, temperature)
            entropy, maxp = entropy_meanmaxp(probabilities)
            opposite = np.zeros_like(probabilities, dtype=bool)
            opposite[prev_cat == "L"] = right
            opposite[prev_cat == "R"] = left
            mix = np.array([probabilities[:, size == k].sum(axis=1).mean() for k in range(5)])
            cross_entropy = mean_ce(model, logits_all, target_all, temperature)
            print("  T {:4.1f}  exp pair% {:.3f}  argmax pair% {:.3f}  pair->opp {:.3f}"
                  "  maxp {:.3f}  Hjoint {:.3f}  CE {:.3f}  size mix {}".format(
                      temperature,
                      float(probabilities[:, pair].sum(axis=1).mean()),
                      float(pair[probabilities.argmax(axis=1)].mean()),
                      float((probabilities * opposite)[prev_pair].sum()
                            / max(int(prev_pair.sum()), 1)),
                      float(maxp.mean()), float(entropy.mean()), cross_entropy,
                      " ".join("{:.3f}".format(v) for v in mix)))
        if rows:
            grid = np.round(np.arange(0.5, args.calib_max + 1e-9, 0.05), 2)
            curve = [(float(t), mean_ce(model, logits_all, target_all, float(t))) for t in grid]
            best_t, best_ce = min(curve, key=lambda item: item[1])
            ce_one = mean_ce(model, logits_all, target_all, 1.0)
            print("  calibration: T* {:.2f}  CE(T=1) {:.4f}  CE(T*) {:.4f}  gain {:.4f}".format(
                best_t, ce_one, best_ce, ce_one - best_ce))


if __name__ == "__main__":
    main()
