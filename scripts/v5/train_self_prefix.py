#!/usr/bin/env python3
"""Stage 3: DAgger self-prefix training + contrastive repetition for v5."""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from vc4k.repetition import loop_cut_rows, token_row_tokens
from vc4k.selfprefix import contrastive_repetition_loss, row_records, self_pair_row
from vc4k.train import resolve_device
from vc4k.v5 import v5_batch_loss
from vc4k.v5.selfprefix import v5_self_prefix_loss
from generate import build_model
from train import load_examples, load_style_targets

EXCLUDE = ("1072867,1128596,1307846,1347618,1359424,1386965,1429714,1557840,1602476,1638216,"
           "1677199,1736080,1921040,1925249,1961221,1984411,2019520,2021201,2163301,2170099,"
           "2347454,272785,415886,424743,434405,587439,598277,642016,829383,928232")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--prefix-dir", required=True)
    parser.add_argument("--data-root", default="data/vc4k/samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--style-targets", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--limit", type=int, default=900,
                        help="teacher examples to load; prefix songs are always included")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--self-prob", type=float, default=0.5)
    parser.add_argument("--self-cuts", type=int, default=6)
    parser.add_argument("--no-loop-cuts", action="store_true",
                        help="diagnostic: use only random cuts, no loop/stutter cuts")
    parser.add_argument("--repeat-weight", type=float, default=0.2)
    parser.add_argument("--repeat-max-period", type=int, default=32)
    parser.add_argument("--repeat-min-span", type=int, default=16)
    parser.add_argument("--repeat-min-repeats", type=float, default=3.0)
    parser.add_argument("--repeat-min-identical", type=int, default=8)
    parser.add_argument("--repeat-song-prob", type=float, default=0.1)
    parser.add_argument("--repeat-loop-prob", type=float, default=0.9)
    parser.add_argument("--repeat-margin", type=float, default=1.0)
    parser.add_argument("--style-dim-dropout", type=float, default=0.25)
    parser.add_argument("--style-dropout", type=float, default=0.1)
    parser.add_argument("--plan-dropout", type=float, default=0.1)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(args.device)
    model, config = build_model(args.ckpt, device)
    model.train()
    band = config.get("band", 16)
    enc_band = config.get("enc_band", 64)

    prefix_dir = Path(args.prefix_dir)
    prefix_names = [path.stem for path in sorted(prefix_dir.glob("*.npz"))]
    if not prefix_names:
        raise SystemExit("no usable prefixes in " + str(prefix_dir))
    args.exclude_sets = EXCLUDE
    args.max_tokens = config.get("max_tokens", 16384)
    teacher_limit = args.limit
    args.songs = ",".join(prefix_names)
    args.limit = 0
    prefix_examples = load_examples(args, device, model.conv_stride, model.max_audio_tokens)
    args.songs = None
    args.limit = teacher_limit
    teacher_examples = load_examples(args, device, model.conv_stride, model.max_audio_tokens)
    by_song = {song: example for example, song in teacher_examples + prefix_examples}
    examples = [(example, song) for song, example in by_song.items()]
    styles = load_style_targets(args.style_targets)

    songs = [song for song in prefix_names if song in by_song]
    self_examples = {song: by_song[song] for song in songs}
    print(f"self-prefix songs {len(songs)}, teacher examples {len(examples)}", flush=True)

    cut_pools: dict[str, list[int]] = {}
    repeat_cut_pools: dict[str, list[int]] = {}
    entry_pools: dict[str, list[int]] = {}
    inside_pools: dict[str, list[int]] = {}
    before_pools: dict[str, list[int]] = {}
    after_pools: dict[str, list[int]] = {}
    cut_rng = random.Random(args.seed + 1)
    for song in songs:
        example = self_examples[song]
        generated = np.load(prefix_dir / (song + ".npz"))
        heads = generated["heads"]
        states = generated["states"]
        rows, _ = token_row_tokens(
            heads, states, bar_slots=example.bar_slots, meter=example.meter,
        )
        records = row_records(heads, states, example.bar_slots, example.meter)
        human_records = row_records(
            example.head_ids, example.state_ids, example.bar_slots, example.meter,
        )
        token_of_row = [record.token_index for record in records]
        row_cuts = loop_cut_rows(
            rows, min_identical=args.repeat_min_identical,
            max_period=args.repeat_max_period, min_span=args.repeat_min_span,
            min_repeats=args.repeat_min_repeats,
            row_slots=[record.slot for record in records],
            human_rows=[(record.slot, record.columns) for record in human_records],
        )
        before = [token_of_row[i] for i in row_cuts["before"] if 0 <= i < len(token_of_row)]
        entry = [token_of_row[i] for i in row_cuts["entry"] if 0 <= i < len(token_of_row)]
        inside = [token_of_row[i] for i in row_cuts["inside"] if 0 <= i < len(token_of_row)]
        after = [token_of_row[i] for i in row_cuts["after"] if 0 <= i < len(token_of_row)]
        random_pool = [record.token_index for record in records]
        if len(random_pool) > args.self_cuts:
            base = sorted(cut_rng.sample(random_pool, args.self_cuts))
        else:
            base = list(random_pool)
        if args.no_loop_cuts:
            cut_pools[song] = sorted(set(base))
            repeat_cut_pools[song] = []
        else:
            cut_pools[song] = sorted(set(base + before + entry + inside + after))
            repeat_cut_pools[song] = sorted(set(before + entry + inside))
        entry_pools[song] = entry
        inside_pools[song] = inside
        before_pools[song] = before
        after_pools[song] = after

    repeat_songs = [song for song in songs if repeat_cut_pools.get(song)]
    print(f"cuts {sum(len(v) for v in cut_pools.values())}; repeat songs {len(repeat_songs)}", flush=True)
    print(f"loop cut pool before {sum(len(v) for v in before_pools.values())} "
          f"entry {sum(len(v) for v in entry_pools.values())} "
          f"inside {sum(len(v) for v in inside_pools.values())} "
          f"after {sum(len(v) for v in after_pools.values())}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    generator = torch.Generator().manual_seed(args.seed)
    rng = random.Random(args.seed + 2)

    def style_for(song):
        values = styles.get(song)
        if values is None:
            return None, None
        style = torch.tensor([values], dtype=torch.float32, device=device)
        mask = torch.ones(1, 7, device=device)
        keep = (torch.rand(7, generator=generator) >= args.style_dim_dropout).float().to(device)
        mask = mask * keep.unsqueeze(0)
        if torch.rand(1, generator=generator) < args.style_dropout:
            mask.zero_()
        return style, mask

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    def save(path: Path, step: int) -> None:
        checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        checkpoint["state_dict"] = model.state_dict()
        checkpoint["config"] = {
            **checkpoint.get("config", {}),
            "self_prefix_steps": args.steps,
            "self_prefix_lr": args.lr,
            "self_prefix_self_prob": args.self_prob,
            "self_prefix_cuts": args.self_cuts,
            "self_prefix_repeat_weight": args.repeat_weight,
            "self_prefix_repeat_margin": args.repeat_margin,
            "self_prefix_repeat_min_identical": args.repeat_min_identical,
            "self_prefix_repeat_song_prob": args.repeat_song_prob,
        }
        checkpoint["step"] = step
        torch.save(checkpoint, path)
        print("saved", path, flush=True)

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        repeat_total = 0.0
        repeat_used = 0
        used = 0
        for _ in range(args.accum):
            if rng.random() < args.self_prob:
                if repeat_songs and rng.random() < args.repeat_song_prob:
                    song = rng.choice(repeat_songs)
                else:
                    song = rng.choice(songs)
                generated = np.load(prefix_dir / (song + ".npz"))
                neg_cuts = repeat_cut_pools.get(song, [])
                if neg_cuts and rng.random() < args.repeat_loop_prob:
                    cut = rng.choice(neg_cuts)
                else:
                    cut = rng.choice(cut_pools[song])
                positive = self_pair_row(self_examples[song], generated, cut, continuation="human")
                if positive is None:
                    continue
                loss, positive_nll = v5_self_prefix_loss(
                    model, self_examples[song], *positive, device, band, enc_band,
                    style=None, style_mask=None, return_nll=True,
                )
                if args.repeat_weight > 0.0 and cut in neg_cuts:
                    negative = self_pair_row(
                        self_examples[song], generated, cut, continuation="generated",
                    )
                    if negative is not None:
                        _, negative_nll = v5_self_prefix_loss(
                            model, self_examples[song], *negative, device, band, enc_band,
                            style=None, style_mask=None, return_nll=True,
                        )
                        repetition = contrastive_repetition_loss(
                            positive_nll, negative_nll, margin=args.repeat_margin,
                        )
                        loss = loss + args.repeat_weight * repetition
                        repeat_total += float(repetition.detach())
                        repeat_used += 1
            else:
                example, song = rng.choice(examples)
                style, mask = style_for(song)
                loss = v5_batch_loss(
                    model, example, style=style, style_mask=mask, device=device,
                    band=band, enc_band=enc_band, plan_weight=1.0,
                    plan_teacher_prob=0.0, plan_dropout=args.plan_dropout,
                    align_weight=0.0, generator=generator,
                )
            (loss / args.accum).backward()
            total += float(loss.detach()) / args.accum
            used += 1
        if used == 0:
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 10 == 0:
            extra = ""
            if repeat_used:
                extra = f" repeat {repeat_total / repeat_used:.3f} ({repeat_used})"
            print(f"step {step:5d} loss {total:.4f} self {100 * args.self_prob:.0f}%{extra}",
                  flush=True)
        if args.save_every and step % args.save_every == 0:
            save(out.with_name(out.stem + f"_step{step}" + out.suffix), step)
    save(out, args.steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
