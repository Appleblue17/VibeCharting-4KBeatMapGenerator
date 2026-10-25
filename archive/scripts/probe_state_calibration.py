#!/usr/bin/env python3
"""Key-state calibration probe: true vs expected chord size and jack rate per POS row.

Teacher-force a set of held-out charts and, on every POS row, compare
  true     non-none keys          (the chart)
  argmax   non-none keys          (greedy teacher-forced prediction)
  expected non-none keys          sum_c (1 - P_c(none))
If expected >> true the state softmax is over-dispersed, which sampling at T=1 turns into the
"too many simultaneous notes / jacks" symptom and justifies the chord-count moment loss.
The jack section repeats each count for consecutive rows no further apart than --jack-slots
slots: truth vs argmax vs the marginal product (an independence baseline). --generate reports
the same counts for the free-running decode. Inference only.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

from vc4k.audio import log_mel_for_song
from vc4k.dataset import whole_song_example
from vc4k.osu import load
from vc4k.samples import read_difficulty
from vc4k.timing import TimingSchedule
from vc4k.tokenizer import HEAD_BAR, HEAD_POS_BASE, NONE
from onset_compare import load_model, val_folders


def slot_index(heads, bar_slots):
    # Absolute mel slot of every head; None for the BAR token itself.
    slots, bar = [], -1
    for h in heads:
        if h == HEAD_BAR:
            bar += 1
            slots.append(None)
        else:
            base = sum(bar_slots[:bar]) if bar >= 0 else 0
            slots.append(base + int(h) - HEAD_POS_BASE)
    return slots


def active_matrix(states):
    # Binary activity per POS row: 1 where the key state is not NONE.
    return [[1.0 if s != NONE else 0.0 for s in row] for row in states]


def jack_expectation(probs, slots, max_gap):
    total = 0.0
    for i in range(1, len(slots)):
        gap = slots[i] - slots[i - 1]
        if gap <= 0 or gap > max_gap:
            continue
        total += sum(a * b for a, b in zip(probs[i - 1], probs[i]))
    return total


def summarize(probs, slots, max_gap):
    counts = [sum(row) for row in probs]
    return {
        "rows": len(probs),
        "mean": (sum(counts) / len(counts)) if counts else 0.0,
        "jack": jack_expectation(probs, slots, max_gap),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", default="data/vc4k/hpc_out/formal4.pt")
    parser.add_argument("--charts", type=int, default=8)
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-difficulty", type=float, default=None)
    parser.add_argument("--max-difficulty", type=float, default=None)
    parser.add_argument("--top-n", type=int, default=None)
    parser.add_argument("--rank-by", default="popularity",
                        choices=("popularity", "playcount", "favourite_count", "rating"))
    parser.add_argument("--band", type=int, default=16)
    parser.add_argument("--enc-band", type=int, default=64)
    parser.add_argument("--jack-slots", type=int, default=12,
                        help="max slot gap for two rows to count as a jack (12 slots = 1/4 beat)")
    parser.add_argument("--generate", action="store_true",
                        help="also report the free-running decode counts")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--gen-seed", type=int, default=0)
    args = parser.parse_args()

    folders = val_folders(
        args.charts, args.limit, args.seed, min_difficulty=args.min_difficulty,
        max_difficulty=args.max_difficulty, top_n=args.top_n, rank_by=args.rank_by,
    )
    print("charts:", ", ".join(f.name for f in folders), flush=True)
    model, config, window, head_mode, weights = load_model(args.checkpoint)
    print("checkpoint", args.checkpoint, "window", window, "head", head_mode)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)

    agg = {k: 0.0 for k in ('true', 'argmax', 'exp', 'tjack', 'ajack', 'ejack')}
    agg['rows'] = 0
    gen_agg = {k: 0.0 for k in ('true', 'jack')}
    gen_agg['rows'] = 0
    for folder in folders:
        osu = sorted(folder.glob('*.osu'))[0]
        audio = sorted(f for f in folder.iterdir()
                       if f.suffix.lower() in ('.mp3', '.ogg', '.wav', '.flac'))[0]
        beatmap = load(osu)
        schedule = TimingSchedule.from_beatmap(beatmap)
        mel, _ = log_mel_for_song(audio, schedule)
        difficulty = read_difficulty(folder)
        ex = whole_song_example(beatmap, schedule, mel, difficulty=difficulty, window=window)
        mel_t = torch.tensor(ex.mel[None], dtype=torch.float32, device=device)
        diff_t = torch.tensor([[difficulty]], device=device)
        heads = torch.tensor(ex.head_ids, device=device)
        states = torch.tensor(ex.state_ids, device=device)
        with torch.no_grad():
            out = model(mel_t, heads[None, :-1], states[None, :-1], diff_t,
                        band=args.band, enc_band=args.enc_band, meter=ex.meter,
                        bar_slots=ex.bar_slots)
        state_logits = out[2][0]
        if getattr(model, "state_head", "independent") == "joint":
            state_logits = model.state_marginal_logits(out[2])[0]
        target_heads, target_states = ex.head_ids[1:], ex.state_ids[1:]
        mask = [h >= HEAD_POS_BASE for h in target_heads]
        pred = state_logits[[i for i, m in enumerate(mask) if m]]
        true_rows = [target_states[i] for i, m in enumerate(mask) if m]
        target_slots = slot_index(target_heads, ex.bar_slots)
        slots = [target_slots[i] for i, m in enumerate(mask) if m]
        probs = F.softmax(pred.float(), dim=-1)
        p_active = (1.0 - probs[..., NONE]).tolist()
        argmax_rows = p_active and [[1.0 if v > 0.5 else 0.0 for v in row] for row in p_active]
        true_bin = active_matrix(true_rows)
        true_sum = summarize(true_bin, slots, args.jack_slots)
        arg_sum = summarize(argmax_rows, slots, args.jack_slots)
        exp_sum = summarize(p_active, slots, args.jack_slots)
        agg['rows'] += true_sum['rows']
        agg['true'] += true_sum['mean'] * true_sum['rows']
        agg['argmax'] += arg_sum['mean'] * arg_sum['rows']
        agg['exp'] += exp_sum['mean'] * exp_sum['rows']
        agg['tjack'] += true_sum['jack']
        agg['ajack'] += arg_sum['jack']
        agg['ejack'] += exp_sum['jack']
        line = ("  {:>28s}  rows {:5d}  true {:.3f}  argmax {:.3f}  exp {:.3f}"
                .format(folder.name, true_sum['rows'], true_sum['mean'],
                        arg_sum['mean'], exp_sum['mean']))
        print(line, flush=True)
        if args.generate:
            with torch.no_grad():
                g_heads, g_states = model.generate(
                    mel_t, diff_t, bars=ex.n_bars, meter=ex.meter, band=args.band,
                    enc_band=args.enc_band, bar_slots=ex.bar_slots,
                    temperature=args.temperature, seed=args.gen_seed)
            g_slots_all = slot_index(g_heads, ex.bar_slots)
            g_slots = [g_slots_all[i] for i, h in enumerate(g_heads) if h >= HEAD_POS_BASE]
            g_rows = [g_states[i] for i, h in enumerate(g_heads) if h >= HEAD_POS_BASE]
            g_probs = active_matrix(g_rows)
            g_sum = summarize(g_probs, g_slots, args.jack_slots)
            gen_agg['rows'] += g_sum['rows']
            gen_agg['true'] += g_sum['mean'] * g_sum['rows']
            gen_agg['jack'] += g_sum['jack']

    rows = max(1.0, agg['rows'])
    print("\n{}".format(args.checkpoint))
    print('  teacher-forced over {:d} POS rows'.format(agg['rows']))
    print('    true   active keys/row {:.4f}'.format(agg['true'] / rows))
    print('    argmax active keys/row {:.4f}'.format(agg['argmax'] / rows))
    print('    expected active keys/row {:.4f}   (expected/true {:.3f})'.format(
        agg['exp'] / rows, agg['exp'] / max(1e-9, agg['true'])))
    print('    jack/row  true {:.5f}  argmax {:.5f}  expected {:.5f}'.format(
        agg['tjack'] / rows, agg['ajack'] / rows, agg['ejack'] / rows))
    if args.generate:
        grows = max(1.0, gen_agg['rows'])
        print('  generated over {:d} POS rows  active keys/row {:.4f}  jack/row {:.5f}'.format(
            gen_agg['rows'], gen_agg['true'] / grows, gen_agg['jack'] / grows))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
