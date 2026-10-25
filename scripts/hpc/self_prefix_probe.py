#!/usr/bin/env python3
"""T1-lite probe: does a model-sampled prefix drift, and how good is the plan target?

Pass 1 runs teacher-forced on the human prefix. Its head/state distributions are sampled to form
a self-generated prefix with the same positions. Pass 2 runs on that prefix and reports the
expected row/cell counts against the human chart. If pass 2 is still ~1.00, one-step self-prefix
training is redundant and T1 needs a real rollout. The same forward pass prints the plan head's
song-level rows/bar target against the human value.
"""
from __future__ import annotations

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
from vc4k.tokenizer import COLUMNS, HEAD_BAR, HEAD_POS_BASE, NONE
from vc4k.train import build_model, resolve_device


def build(ckpt_path: str, device: str):
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    config = checkpoint.get("config", {})
    state = checkpoint["state_dict"]
    model = build_model(
        d_model=config.get("d_model", 64), nhead=4,
        enc_layers=config.get("layers", 2), dec_layers=config.get("layers", 2),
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


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--songs", required=True)
    parser.add_argument("--data-root", default="data/vc4k/samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, config = build(args.ckpt, device)
    band = config.get("band", 16)
    enc_band = config.get("enc_band", 64)
    joint_map = torch.tensor([joint_state_tuple(i) for i in range(STATE_JOINT)],
                             dtype=torch.long, device=device)
    rows = []
    for song in [s.strip() for s in args.songs.split(",") if s.strip()]:
        folder = Path(args.data_root) / song
        osu_path = sorted(folder.glob("*.osu"))[0]
        beatmap = load(osu_path)
        schedule = TimingSchedule.from_beatmap(beatmap)
        cached = Path(args.cache) / (folder.name + ".npy")
        mel = np.load(cached) if cached.exists() else log_mel_for_song(find_audio(folder), schedule)[0]
        example = whole_song_example(beatmap, schedule, mel, difficulty=read_difficulty(folder),
                                     window="audio")
        mel_t = torch.tensor(example.mel[None], dtype=torch.float32, device=device)
        diff_t = torch.tensor([[example.difficulty]], dtype=torch.float32, device=device)
        heads = torch.tensor(example.head_ids, dtype=torch.long, device=device)
        states = torch.tensor(example.state_ids, dtype=torch.long, device=device)
        with torch.no_grad():
            memory = model.encode(mel_t, diff_t, enc_band=enc_band, meter=example.meter,
                                  bar_slots=example.bar_slots)
            plan = model.predict_plan(memory, example.bar_slots) if model.plan_window_bars > 0 else None
            struct_logits, pos_logits, state_logits = model(
                mel_t, heads[:-1][None], states[:-1][None], diff_t, memory=memory, band=band,
                meter=example.meter, bar_slots=example.bar_slots, plan=plan)
            p_pos = F.softmax(struct_logits[0].float(), dim=-1)[:, 1]
            is_sampled_pos = torch.bernoulli(p_pos).bool()
            sampled = torch.full((heads.shape[0] - 1,), HEAD_BAR, dtype=torch.long, device=device)
            sampled_state = torch.zeros((heads.shape[0] - 1, COLUMNS), dtype=torch.long, device=device)
            idx = is_sampled_pos.nonzero().squeeze(-1)
            if idx.numel():
                chosen_pos = torch.multinomial(
                    F.softmax(pos_logits[0].float(), dim=-1)[idx], 1).squeeze(-1)
                sampled[idx] = HEAD_POS_BASE + chosen_pos
                chosen_joint = torch.multinomial(
                    F.softmax(state_logits[0].float(), dim=-1)[idx], 1).squeeze(-1)
                sampled_state[idx] = joint_map[chosen_joint]
            head_in2 = torch.cat([heads[:1], sampled[:-1]])
            state_in2 = torch.cat([states[:1], sampled_state[:-1]])
            struct2, _, state2 = model(
                mel_t, head_in2[None], state_in2[None], diff_t, memory=memory, band=band,
                meter=example.meter, bar_slots=example.bar_slots, plan=plan)
            p_pos2 = F.softmax(struct2[0].float(), dim=-1)[:, 1]
            probs2 = F.softmax(state2[0].float(), dim=-1)
            e_k2 = (probs2 * (joint_map != NONE).sum(-1).float().unsqueeze(0)).sum(-1)
        target = heads[1:]
        target_state = states[1:]
        is_pos = target >= HEAD_POS_BASE
        gold_rows = float(is_pos.sum())
        gold_cells = float((target_state != NONE).sum())
        e2_rows = float(p_pos2.sum())
        e2_cells = float((p_pos2 * e_k2).sum())
        sampled_rows = float((sampled != HEAD_BAR).sum())
        sampled_cells = float((sampled_state != NONE).sum())
        plan_rows = float("nan")
        if plan is not None and model.plan_window_bars > 0:
            width = model.plan_window_bars
            bars = torch.tensor(
                [min(width, example.n_bars - i * width) for i in range(plan.shape[1])],
                dtype=torch.float32, device=device).clamp_min(1.0)
            mean_rows = (torch.expm1(3.0 * plan[0, :, 0]) * bars).sum() / bars.sum()
            plan_rows = float(mean_rows)
        rows.append((song, gold_rows, gold_cells, sampled_rows, sampled_cells,
                     e2_rows, e2_cells, plan_rows, example.n_bars))
        print("{:22s} gold {:6.0f}r/{:6.0f}c | sampled {:6.0f}r/{:6.0f}c | pass2 E {:7.1f}r/{:7.1f}c"
              " -> {:5.3f}/{:5.3f} | plan {:6.2f} rows/bar vs gold {:6.2f}".format(
                  song, gold_rows, gold_cells, sampled_rows, sampled_cells, e2_rows, e2_cells,
                  e2_rows / max(gold_rows, 1.0), e2_cells / max(gold_cells, 1.0),
                  plan_rows, gold_rows / example.n_bars), flush=True)
    if rows:
        g_r = sum(r[1] for r in rows); g_c = sum(r[2] for r in rows)
        s_r = sum(r[3] for r in rows); s_c = sum(r[4] for r in rows)
        e_r = sum(r[5] for r in rows); e_c = sum(r[6] for r in rows)
        print("MEAN sampled_rows {:.3f} sampled_cells {:.3f} pass2_rows {:.3f} pass2_cells {:.3f}".format(
            s_r / max(g_r, 1.0), s_c / max(g_c, 1.0), e_r / max(g_r, 1.0), e_c / max(g_c, 1.0)),
            flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
