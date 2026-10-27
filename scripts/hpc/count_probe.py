#!/usr/bin/env python3
"""Teacher-forced count probe (v4a.3 D1).

For one checkpoint and a list of songs, run a single teacher-forced forward pass and compare the
decoder's *expected* row and cell counts against the human chart:

    E[rows]  = sum_t P(POS at t)
    E[cells] = sum_t P(POS at t) * E[active columns at t]

The point is to separate two hypotheses for the per-song level error:

  * teacher-forced ratio already far from 1  -> the rate is biased even with the human prefix
    (a direct gold-count training loss can fix it);
  * teacher-forced ratio ~= 1, generated ratio far from 1 -> the model is locally calibrated but
    drifts on its own prefix (an exposure-bias / level-input problem).

The first/second-half split catches a rate bias that grows with bar index. When --gen-root is
given, the notes of the already-generated chart for the same song are printed next to it; no
generation happens here.

Plan checkpoints are probed with their *predicted* plan, which is what generation used.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

import numpy as np
import torch
import torch.nn.functional as F

from vc4k.audio import log_mel_for_song
from vc4k.dataset import whole_song_example
from vc4k.model import STATE_JOINT, joint_state_tuple, load_state
from vc4k.osu import load
from vc4k.samples import find_audio, parse_stem_strides, read_difficulty
from vc4k.timing import TimingSchedule
from vc4k.tokenizer import HEAD_BAR, HEAD_POS_BASE, NONE
from vc4k.train import build_model, resolve_device


def build(ckpt_path: str, device: str):
    checkpoint = torch.load(ckpt_path, map_location="cpu")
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
        max_bars=state["bar_pos.weight"].shape[0],
        max_audio_tokens=(state["enc_pos.weight"].shape[0] if "enc_pos.weight" in state
                          else config.get("max_audio_tokens", 16384)),
        max_tokens=(state["dec_pos.weight"].shape[0] if "dec_pos.weight" in state
                    else config.get("max_tokens", 16384)),
        difficulty_in_decoder=config.get("difficulty_in_decoder", True),
        head_mode="single" if "head_out.weight" in state else "factored",
        state_head="joint" if "state_joint_out.weight" in state else "independent",
        use_summaries=config.get("use_summaries", True),
        time_embed=config.get("time_embed", "dec_bar_pos.weight" in state),
        model_version=config.get("model_version", "v1"),
        cross_band=config.get("cross_band", 32),
        rope=config.get("rope", False),
        plan_window_bars=config.get("plan_window_bars", 0),
        plan_global_context=config.get("plan_global_context", False),
    )
    load_state(model, state)
    model.to(device).eval()
    return model, config


def active_counts(model, state_logits):
    """Expected number of active columns per row."""
    probs = F.softmax(state_logits.float(), dim=-1)
    if model.state_head == "joint":
        rows = [joint_state_tuple(index) for index in range(STATE_JOINT)]
        counts = torch.tensor(
            [sum(1 for state in row if state != NONE) for row in rows],
            dtype=torch.float32, device=state_logits.device,
        )
        return (probs * counts.unsqueeze(0)).sum(dim=-1)
    return (1.0 - probs[..., NONE]).sum(dim=-1)


def ratio(expected: torch.Tensor, gold: torch.Tensor) -> float:
    return float(expected) / max(float(gold), 1.0)


def probe_song(model, config, data_root: Path, cache_dir: Path, song: str, gen_dir: Path | None,
               gen_name: str, device: str) -> dict:
    folder = data_root / song
    osu_path = sorted(folder.glob("*.osu"))[0]
    beatmap = load(osu_path)
    schedule = TimingSchedule.from_beatmap(beatmap)
    cached = cache_dir / (folder.name + ".npy")
    if cached.exists():
        mel = np.load(cached)
    else:
        mel, _ = log_mel_for_song(find_audio(folder), schedule)
    difficulty = read_difficulty(folder)
    example = whole_song_example(beatmap, schedule, mel, difficulty=difficulty, window="audio")

    mel_t = torch.tensor(example.mel[None], dtype=torch.float32, device=device)
    diff_t = torch.tensor([[example.difficulty]], dtype=torch.float32, device=device)
    heads = torch.tensor(example.head_ids, dtype=torch.long, device=device)
    states = torch.tensor(example.state_ids, dtype=torch.long, device=device)
    band = config.get("band", 16)
    enc_band = config.get("enc_band", 64)
    with torch.no_grad():
        memory = model.encode(mel_t, diff_t, enc_band=enc_band, meter=example.meter,
                              bar_slots=example.bar_slots)
        plan = model.predict_plan(memory, example.bar_slots) if model.plan_window_bars > 0 else None
        struct_logits, _, state_logits = model(
            mel_t, heads[:-1][None], states[:-1][None], diff_t, memory=memory, band=band,
            meter=example.meter, bar_slots=example.bar_slots, plan=plan,
        )
        p_pos = F.softmax(struct_logits[0].float(), dim=-1)[:, 1]
        e_k = active_counts(model, state_logits[0])

    head_target = heads[1:]
    state_target = states[1:]
    is_pos = head_target >= HEAD_POS_BASE
    bar = (torch.cumsum((head_target == HEAD_BAR).long(), dim=0) - 1).clamp_min(0)
    bar = bar.clamp(max=max(example.n_bars - 1, 0))
    mid = max(example.n_bars // 2, 1)
    first = bar < mid
    second = ~first

    def sums(mask):
        return (p_pos[mask].sum(), (p_pos[mask] * e_k[mask]).sum(),
                is_pos[mask].float().sum(), (state_target[mask] != NONE).float().sum())

    e_rows, e_cells, g_rows, g_cells = sums(torch.ones_like(first))
    h1_rows, h1_cells, g1_rows, g1_cells = sums(first)
    h2_rows, h2_cells, g2_rows, g2_cells = sums(second)
    generated = None
    if gen_dir is not None:
        # One song's chart only: a bare **/name glob picks the first song for every row.
        candidates = [gen_dir / song / gen_name] if (gen_dir / song / gen_name).exists() else []
        if not candidates and (gen_dir / song).is_dir():
            candidates = sorted((gen_dir / song).glob("*.osu"))
        if candidates:
            generated = len(load(candidates[0]).hit_objects)
    return {
        "song": song, "gold_rows": float(g_rows), "e_rows": float(e_rows),
        "gold_notes": float(len(beatmap.hit_objects)),
        "gold_cells": float(g_cells), "e_cells": float(e_cells),
        "r_rows": ratio(e_rows, g_rows), "r_cells": ratio(e_cells, g_cells),
        "r_rows_h1": ratio(h1_rows, g1_rows), "r_rows_h2": ratio(h2_rows, g2_rows),
        "r_cells_h1": ratio(h1_cells, g1_cells), "r_cells_h2": ratio(h2_cells, g2_cells),
        "gen_notes": generated,
        "sums": (float(e_rows), float(g_rows), float(e_cells), float(g_cells),
                 float(h1_rows), float(g1_rows), float(h2_rows), float(g2_rows)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--arm", default="")
    parser.add_argument("--songs", required=True, help="comma-separated chart folder names")
    parser.add_argument("--data-root", default="data/vc4k/samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--gen-root", default=None,
                        help="directory of already-generated charts (optional)")
    parser.add_argument("--gen-name", default="pred.osu")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, config = build(args.ckpt, device)
    arm = args.arm or Path(args.ckpt).stem
    print("arm {}  ckpt {}  plan_window_bars {}  device {}".format(
        arm, args.ckpt, model.plan_window_bars, device),
        flush=True)
    gen_dir = Path(args.gen_root) if args.gen_root else None
    totals = [0.0] * 8
    gen, gen_gold_notes, gen_gold_cells, gen_songs = 0.0, 0.0, 0.0, 0
    for song in [item.strip() for item in args.songs.split(",") if item.strip()]:
        row = probe_song(model, config, Path(args.data_root), Path(args.cache), song,
                         gen_dir, args.gen_name, device)
        print(
            "  {song:22s} gold_rows {gold_rows:7.0f}  E_rows {e_rows:8.1f}  r_rows {r_rows:5.3f}"
            " | gold_cells {gold_cells:7.0f}  E_cells {e_cells:8.1f}  r_cells {r_cells:5.3f}"
            " | h1 {r_rows_h1:5.3f}/{r_cells_h1:5.3f}  h2 {r_rows_h2:5.3f}/{r_cells_h2:5.3f}"
            " | gen {gen_notes}".format(**row), flush=True)
        for index, value in enumerate(row["sums"]):
            totals[index] += value
        if row["gen_notes"] is not None:
            gen += row["gen_notes"]
            gen_gold_notes += row["gold_notes"]
            gen_gold_cells += row["gold_cells"]
            gen_songs += 1
    e_rows, g_rows, e_cells, g_cells, e1, g1, e2, g2 = totals
    print("MEAN arm={} r_rows={:.3f} r_cells={:.3f} r_rows_h1={:.3f} r_rows_h2={:.3f}".format(
        arm, e_rows / max(g_rows, 1.0), e_cells / max(g_cells, 1.0),
        e1 / max(g1, 1.0), e2 / max(g2, 1.0)), flush=True)
    if gen_songs:
        # gold_cells counts hold tails as active cells, so it is a cell total, not a note total.
        # Comparing generated notes with gold_cells understates the note ratio by the hold share.
        print(
            "GEN   arm={} notes={:.0f} gold_notes={:.0f} ratio_notes={:.3f}"
            " gold_cells={:.0f} notes_per_gold_cell={:.3f} songs={}".format(
                arm, gen, gen_gold_notes, gen / max(gen_gold_notes, 1.0),
                gen_gold_cells, gen / max(gen_gold_cells, 1.0), gen_songs),
            flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
