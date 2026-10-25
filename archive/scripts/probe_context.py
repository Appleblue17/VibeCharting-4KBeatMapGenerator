#!/usr/bin/env python3
"""Do the decoder's per-bar summary tokens actually change its output?

Teacher-force a chart and compare the joint head's top-1 token with the real memory against the same
memory with the summary rows (memory[:, audio_len:]) replaced by the cross-bar mean, a one-bar roll,
a fixed random permutation, or zeros. Two causally clean numbers:

  agree   fraction of rows whose top-1 token is unchanged by the ablation (1.0 = summaries unused);
  KL      mean per-row KL( P_normal || P_ablated ) over the joint head (0 = summaries unused).

A control ablation (summaries left alone) must give agree=1.0 / KL=0. If summary attention mass is
~0 (probe_attention.py) and the ablation barely moves the output, the encoder's only whole-
song/whole-bar context channel is dead and the decoder is driven by local audio + its own position.

Usage: python scripts/probe_context.py data/vc4k/out/dbg_ctrl.pt [--song 1412241_2911240]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, "src")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from vc4k.audio import log_mel_for_song
from vc4k.dataset import whole_song_example
from vc4k.osu import load
from vc4k.timing import TimingSchedule
from probe_attention import load_model


def joint_log_probs(model, ex, memory, difficulty):
    heads = torch.tensor(ex.head_ids)[None]
    states = torch.tensor(ex.state_ids)[None]
    struct, pos, _ = model(
        torch.tensor(ex.mel[None]), heads[:, :-1], states[:, :-1],
        torch.tensor([[difficulty]]), memory=memory, band=16)
    return model.head_log_probs(struct, pos)[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--song", default="1412241_2911240")
    parser.add_argument("--difficulty", type=float, default=5.0)
    parser.add_argument("--enc-band", type=int, default=64)
    args = parser.parse_args()

    folder = Path("data/vc4k/samples") / args.song
    osu = sorted(folder.glob("*.osu"))[0]
    audio = sorted(f for f in folder.iterdir() if f.suffix.lower() in (".mp3", ".ogg", ".wav", ".flac"))[0]
    bm = load(osu)
    schedule = TimingSchedule.from_beatmap(bm)
    mel, _ = log_mel_for_song(str(audio), schedule)
    ex = whole_song_example(bm, schedule, mel, difficulty=args.difficulty, window="audio")
    model = load_model(args.checkpoint)
    difficulty = torch.tensor([[args.difficulty]])

    with torch.no_grad():
        memory, summaries = model.encode(
            torch.tensor(ex.mel[None]), difficulty, args.enc_band, ex.meter, ex.bar_slots,
            return_bar_summaries=True)
        if summaries is None:
            print("checkpoint", args.checkpoint, "song", args.song,
                  "has no summary tokens (use_summaries=False); nothing to ablate")
            return
        audio_len = memory.shape[1] - summaries.shape[1]
        normal = joint_log_probs(model, ex, memory, args.difficulty)

        summaries = memory[:, audio_len:]
        n_bars = summaries.shape[1]
        mean = summaries.mean(dim=1, keepdim=True).expand_as(summaries)
        permutation = torch.randperm(
            n_bars, generator=torch.Generator().manual_seed(0), device=summaries.device)
        # mean removes the content, roll/permutation keep the content but move it to the wrong bar:
        # if the decoder truly reads summary identity, roll and permutation must change the output
        # as much as (or more than) the mean; if all three are ~0 it is an attention sink.
        ablations = {
            "control (identity)": memory.clone(),
            "summaries = cross-bar mean": torch.cat([memory[:, :audio_len], mean], dim=1),
            "summaries = rolled 1 bar": torch.cat(
                [memory[:, :audio_len], summaries.roll(1, dims=1)], dim=1),
            "summaries = random permutation": torch.cat(
                [memory[:, :audio_len], summaries[:, permutation]], dim=1),
            "summaries = zero": torch.cat(
                [memory[:, :audio_len], torch.zeros_like(summaries)], dim=1),
        }
    print("checkpoint", args.checkpoint, "song", args.song, "rows", normal.shape[0],
          "audio tokens", audio_len, "summaries", summaries.shape[1])
    base = None
    for name, mem in ablations.items():
        with torch.no_grad():
            logp = joint_log_probs(model, ex, mem, args.difficulty)
        agree = float((logp.argmax(-1) == normal.argmax(-1)).float().mean())
        kl = float((normal.exp() * (normal - logp)).sum(-1).mean())
        if base is None:
            base = (agree, kl)
        print("  %-28s top1-agree %.4f   mean KL %.6f" % (name, agree, kl))


if __name__ == "__main__":
    main()
