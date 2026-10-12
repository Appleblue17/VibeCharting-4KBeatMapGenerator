#!/usr/bin/env python3
"""Does the generated chart follow the local audio? (acceptance metrics for ISS-25 / ISS-27)

onset-F1 and event-F1 are flat whether or not the model reads the music (ISS-21 / ISS-25), so this
report scores two metrics that are not:

  energy-corr  Pearson correlation, across bars, between the generated row count and the bar audio
               RMS. Human reference +0.34..+0.53; a model that ignores the audio is ~0 or negative.
  onset ratio  Mean librosa onset strength at the generated row times divided by the mean at random
               times in the same span. 1.0 = no alignment; higher is better (human ~1.0-1.1; the old
               models were 0.81-0.96).
  quiet rows   Fraction of generated rows that fall in the lowest-energy decile of bars.
  swap corr    With --swap, corr(rows_real, rows_bar-shuffled-audio). Near +1 means the output is
               the same whatever the audio does; lower means the chart actually depends on the music.

Every model row is printed next to the same metric for the reference chart on that song, so a model
number is always interpretable against the human one.

Usage:
  .venv/bin/python scripts/audio_alignment_report.py name=path [name=path ...] \
      --charts 4 --limit 16400 --seed 0 --temperature 1.0
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import librosa
import numpy as np
import torch

from vc4k.audio import load_mono, log_mel_for_song, slot_times_ms
from vc4k.dataset import whole_song_example
from vc4k.rhythm import onset_slots
from vc4k.tokenizer import from_ids
from vc4k.train import resolve_device

from onset_compare import load_model, val_folders


def bar_energy(mel: np.ndarray, bar_slots: list[int]) -> np.ndarray:
    """Mean linear-scale mel energy of each bar (log-mel is in dB, matching audio_use.py)."""
    energy = []
    offset = 0
    for slots in bar_slots:
        piece = mel[offset:offset + slots]
        energy.append(float(np.mean(10 ** (piece / 10))) if piece.size else 0.0)
        offset += slots
    return np.array(energy, dtype=np.float64)


def rows_per_bar(head_ids: list[int], n_bars: int) -> np.ndarray:
    counts = np.zeros(n_bars, dtype=np.float64)
    bar = -1
    for head in head_ids:
        if head == 0:
            bar += 1
        elif 0 <= bar < n_bars:
            counts[bar] += 1
    return counts


def shuffle_blocks(mel: np.ndarray, bar_slots: list[int], seed: int = 0) -> np.ndarray:
    """Bar-shuffle the mel: same marginal content, destroyed musical order."""
    rng = np.random.default_rng(seed)
    blocks, offset = [], 0
    for slots in bar_slots:
        blocks.append(mel[offset:offset + slots])
        offset += slots
    rng.shuffle(blocks)
    return np.concatenate(blocks + [mel[offset:]], axis=0)


def corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def onset_ratio(times_ms: np.ndarray, onset_times: np.ndarray, env: np.ndarray, seed: int = 0):
    """(mean onset strength at the given times, random baseline, ratio) in the same span."""
    if len(times_ms) == 0:
        return float("nan"), float("nan"), float("nan")
    times = np.asarray(times_ms, dtype=float)
    at_rows = np.interp(times, onset_times, env)
    rng = np.random.default_rng(seed)
    random = rng.uniform(times.min(), max(times.max(), times.min() + 1.0), size=len(times) * 10)
    at_random = np.interp(random, onset_times, env)
    return (float(at_rows.mean()), float(at_random.mean()),
            float(at_rows.mean() / max(1e-9, at_random.mean())))


def score_report(model, schedule, example, audio_path, temperature, seed, device, swap=False,
                 band=16, enc_band=64):
    """One decoded chart + the reference chart, scored on audio alignment.

    swap=True also decodes with the mel bar-shuffled and returns corr(rows_real, rows_shuffled):
    near 1.0 means the output is the same regardless of the audio (causal non-use); lower means the
    generated chart actually depends on the musical content.
    """
    mel_tensor = torch.tensor(example.mel[None], dtype=torch.float32, device=device)
    difficulty = torch.tensor([[example.difficulty]], device=device)
    heads, states = model.generate(
        mel_tensor, difficulty, bars=example.n_bars, meter=example.meter,
        band=band, enc_band=enc_band, bar_slots=example.bar_slots,
        temperature=temperature, seed=seed,
    )
    energy = bar_energy(example.mel, example.bar_slots)
    y, sr = load_mono(str(audio_path), sr=22050)
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=256)
    # Frame times derived from the envelope length, so xp/fp always match (times_like can disagree
    # by a frame depending on the librosa version).
    onset_times = np.arange(len(env)) * 256.0 / sr * 1000.0
    total_slots = sum(example.bar_slots)
    slot_ms = slot_times_ms(schedule, total_slots)

    def metrics(head_ids, state_ids):
        counts = rows_per_bar(head_ids, example.n_bars)
        slots = onset_slots(from_ids(head_ids, state_ids), example.bar_slots)
        times = np.array([slot_ms[min(s, len(slot_ms) - 1)] for s in slots], dtype=float)
        _, _, ratio = onset_ratio(times, onset_times, env, seed)
        quiet = energy <= np.quantile(energy, 0.1)
        quiet_rows = float(counts[quiet].sum() / max(1.0, counts.sum()))
        return corr(counts, energy), ratio, quiet_rows, int(counts.sum())

    generated = metrics(heads, states)
    reference = metrics(example.head_ids, example.state_ids)
    swap_corr = float("nan")
    if swap:
        shuffled = shuffle_blocks(example.mel, example.bar_slots, seed)
        swap_example = replace(example, mel=shuffled)
        swap_heads, swap_states = model.generate(
            torch.tensor(swap_example.mel[None], dtype=torch.float32, device=device),
            torch.tensor([[swap_example.difficulty]], device=device),
            bars=swap_example.n_bars, meter=swap_example.meter, band=band, enc_band=enc_band,
            bar_slots=swap_example.bar_slots, temperature=temperature, seed=seed,
        )
        swap_corr = corr(rows_per_bar(heads, example.n_bars),
                         rows_per_bar(swap_heads, example.n_bars))
    return generated, reference, swap_corr


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", help="name=path pairs")
    parser.add_argument("--charts", type=int, default=4)
    parser.add_argument("--limit", type=int, default=16400)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-difficulty", type=float, default=None)
    parser.add_argument("--max-difficulty", type=float, default=None)
    parser.add_argument("--top-n", type=int, default=None,
                        help="must match the training run, or the report charts may be in training")
    parser.add_argument("--rank-by", default="popularity",
                        choices=("popularity", "playcount", "favourite_count", "rating"))
    parser.add_argument("--band", type=int, default=16)
    parser.add_argument("--enc-band", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--device", default="auto", help="'auto' (cuda when available), 'cuda', 'cpu'")
    parser.add_argument("--swap", action="store_true",
                        help="also decode with the mel bar-shuffled and report corr(real, shuffled)")
    args = parser.parse_args()

    args.device = resolve_device(args.device)
    folders = val_folders(
        args.charts, args.limit, args.seed, min_difficulty=args.min_difficulty,
        max_difficulty=args.max_difficulty, top_n=args.top_n, rank_by=args.rank_by,
    )
    prepared = []
    for folder in folders:
        osu = sorted(folder.glob("*.osu"))[0]
        audio = sorted(f for f in folder.iterdir()
                       if f.suffix.lower() in (".mp3", ".ogg", ".wav", ".flac"))[0]
        from vc4k.osu import load
        from vc4k.samples import read_difficulty
        from vc4k.timing import TimingSchedule
        beatmap = load(osu)
        schedule = TimingSchedule.from_beatmap(beatmap)
        mel, _ = log_mel_for_song(str(audio), schedule)
        example = whole_song_example(beatmap, schedule, mel,
                                     difficulty=read_difficulty(folder), window="audio")
        prepared.append((folder.name, schedule, example, audio))
        print("prepared", folder.name, flush=True)

    print("\n{:>4s} {:>12s} {:>8s} {:>8s} {:>9s}".format(
        "T", "corr(energy)", "ratio", "quiet", "rows"))
    for spec in args.checkpoints:
        name, path = spec.split("=", 1)
        model, config, window, head, weights = load_model(path)
        model.to(args.device)
        print("\n{}  {}  window={}  head={}  device={}".format(
            name, path, window, head, args.device), flush=True)
        sums = {"corr": [], "ratio": [], "quiet": [], "rows": [], "swap": []}
        refs = {"corr": [], "ratio": [], "quiet": []}
        for folder_name, schedule, example, audio in prepared:
            generated, reference, swap_corr = score_report(
                model, schedule, example, audio, args.temperature, args.seed, args.device,
                swap=args.swap, band=args.band, enc_band=args.enc_band)
            corr_v, ratio_v, quiet_v, rows = generated
            print("  {:24s} corr {:+.2f}  ratio {:.3f}  quiet {:.1%}  rows {:5d}  swap {:+5.2f}   [ref corr {:+.2f} ratio {:.3f}]".format(
                folder_name, corr_v, ratio_v, quiet_v, rows, swap_corr, reference[0], reference[1]))
            sums["corr"].append(corr_v)
            sums["ratio"].append(ratio_v)
            sums["quiet"].append(quiet_v)
            sums["rows"].append(rows)
            sums["swap"].append(swap_corr)
            refs["corr"].append(reference[0])
            refs["ratio"].append(reference[1])
            refs["quiet"].append(reference[2])
        print("  MEAN corr {:+.2f}  ratio {:.3f}  quiet {:.1%}  rows {:.0f}  swap {:+.2f}   [ref corr {:+.2f} ratio {:.3f} quiet {:.1%}]".format(
            np.nanmean(sums["corr"]), np.nanmean(sums["ratio"]), np.nanmean(sums["quiet"]),
            np.mean(sums["rows"]), np.nanmean(sums["swap"]), np.nanmean(refs["corr"]),
            np.nanmean(refs["ratio"]), np.nanmean(refs["quiet"])))
        del model
    return 0


if __name__ == "__main__":
    raise SystemExit(main())