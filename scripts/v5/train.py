#!/usr/bin/env python3
"""Teacher-forced v5 training entry (stage 1).

This is intentionally separate from scripts/hpc/train_self_prefix.py: v5's conditioning and
loss are versioned in src/vc4k/v5, and the v2/v3 path must stay unchanged.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from vc4k.dataset import whole_song_example
from vc4k.model import load_state
from vc4k.osu import load
from vc4k.samples import find_charts, parse_stem_strides, read_difficulty, set_key
from vc4k.timing import TimingSchedule
from vc4k.tokenizer import encode_tokens
from vc4k.train import resolve_device
from vc4k.v5 import V5Model, alignment_weight, load_v2_backbone, v5_batch_loss


def load_style_targets(path: str | None, style_dims: int = 7):
    if not path:
        return {}
    data = np.load(path)
    songs = [str(song) for song in data["songs"]]
    # Prefer the raw MSD table: it keeps one consistent ruler across dimensions.
    # The old residual-z table remains a fallback for pre-v6 target files.
    values = np.asarray(data["raw"], dtype=np.float32) if "raw" in data else np.asarray(
        data["msd"], dtype=np.float32)
    if values.ndim != 2 or values.shape[1] not in (7, 8):
        raise ValueError("style targets must be [N, 7] or [N, 8]")
    if style_dims == 7 and values.shape[1] == 8:
        values = values[:, 1:]
    elif style_dims == 8 and values.shape[1] != 8:
        raise ValueError("style_dims=8 requires an eight-column target table")
    return {song: values[index].tolist() for index, song in enumerate(songs)}


class LazyExamples:
    """Build one whole-song example per step instead of keeping 8k mel crops in RAM."""

    def __init__(self, charts):
        self.charts = charts

    def __len__(self):
        return len(self.charts)

    def __getitem__(self, index):
        folder, osu_path, cache_path, difficulty = self.charts[index]
        beatmap = load(osu_path)
        schedule = TimingSchedule.from_beatmap(beatmap)
        mel = np.load(cache_path)
        example = whole_song_example(
            beatmap, schedule, mel, difficulty=difficulty, window="audio",
        )
        return example, folder.name


def load_examples(args, device: str, conv_stride: int, max_audio_tokens: int):
    charts = find_charts(Path(args.data_root), require_audio=False)
    excluded = {part for part in (args.exclude_sets or "").split(",") if part}
    charts = [chart for chart in charts if set_key(chart[0]) not in excluded]
    wanted = {part for part in (args.songs or "").split(",") if part}
    if wanted:
        charts = [chart for chart in charts if chart[0].name in wanted]
    random.Random(args.seed).shuffle(charts)
    if args.limit:
        charts = charts[: args.limit]
    examples = []
    for folder, osu_path, _audio in charts:
        cache_path = Path(args.cache) / (folder.name + ".npy")
        if not cache_path.exists():
            continue
        try:
            beatmap = load(osu_path)
            schedule = TimingSchedule.from_beatmap(beatmap)
            mel_len = int(np.load(cache_path, mmap_mode="r").shape[0])
            if mel_len // conv_stride > max_audio_tokens:
                continue
            if len(encode_tokens(beatmap, schedule)) - 1 > args.max_tokens:
                continue
            examples.append((folder, osu_path, cache_path, read_difficulty(folder)))
        except Exception as error:
            print("skip", folder.name, str(error)[:120], flush=True)
    if not examples:
        raise SystemExit("no usable examples")
    print("examples", len(examples), "device", device, flush=True)
    return LazyExamples(examples)


def build_model(args):
    kwargs = dict(
        d_model=args.d_model, nhead=args.nhead, enc_layers=args.layers,
        dec_layers=args.layers, conv_stride=args.conv_stride, dropout=args.dropout,
        max_bars=args.max_bars, max_audio_tokens=args.max_audio_tokens,
        max_tokens=args.max_tokens, cross_band=args.cross_band, rope=False,
        state_head="joint", time_embed=True, window_bars=args.window_bars,
        window_channels=6, window_layers=args.window_layers, max_windows=args.max_windows,
        style_dims=args.style_dims,
    )
    source = args.resume or args.init_ckpt
    init = None
    if source:
        init = torch.load(source, map_location="cpu", weights_only=False)
        cfg = init.get("config", {})
        kwargs.update(
            d_model=cfg.get("d_model", 256), nhead=4,
            enc_layers=cfg.get("layers", 6), dec_layers=cfg.get("layers", 6),
            conv_stride=cfg.get("conv_stride", 8),
            stem_strides=parse_stem_strides(cfg.get("stem_strides")),
            dropout=cfg.get("dropout", 0.0),
            cross_band=cfg.get("cross_band", 128), rope=cfg.get("rope", False),
            max_bars=init["state_dict"]["bar_pos.weight"].shape[0],
            max_audio_tokens=cfg.get("max_audio_tokens", args.max_audio_tokens),
            max_tokens=cfg.get("max_tokens", args.max_tokens),
            window_bars=cfg.get("window_bars", args.window_bars),
            window_channels=cfg.get("window_channels", 6),
            window_layers=cfg.get("window_layers", args.window_layers),
            max_windows=cfg.get("max_windows", args.max_windows),
            style_dims=args.style_dims,
        )
    model = V5Model(**kwargs)
    if init is not None:
        if args.resume:
            load_state(model, init["state_dict"])
            print("resumed full state at step", init.get("step"), flush=True)
        else:
            report = load_v2_backbone(model, init["state_dict"])
            print("warm start loaded", report["loaded"], "new", len(report["new"]), flush=True)
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/vc4k/samples")
    parser.add_argument("--cache", default="data/vc4k/mel")
    parser.add_argument("--style-targets", default=None)
    parser.add_argument("--exclude-sets", default=None,
                        help="comma-separated beatmapset ids to hold out")
    parser.add_argument("--songs", default=None,
                        help="optional comma-separated chart folder names for a smoke run")
    parser.add_argument("--init-ckpt", default=None)
    parser.add_argument("--resume", default=None,
                        help="full v5 checkpoint to resume from; --steps is the total target step")
    parser.add_argument("--out", required=True)
    parser.add_argument("--log-jsonl", default=None,
                        help="append one JSON record per step for the loss curve")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--accum", type=int, default=1)
    parser.add_argument("--band", type=int, default=16)
    parser.add_argument("--enc-band", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--plan-weight", type=float, default=1.0)
    parser.add_argument("--plan-teacher-prob", type=float, default=1.0)
    parser.add_argument("--plan-teacher-final", type=float, default=None,
                        help="linearly move plan teacher probability to this value")
    parser.add_argument("--plan-teacher-steps", type=int, default=0,
                        help="steps for the plan teacher schedule (0 = --steps)")
    parser.add_argument("--plan-dropout", type=float, default=0.0)
    parser.add_argument("--align-start", type=float, default=0.1)
    parser.add_argument("--align-decay-steps", type=int, default=2000)
    parser.add_argument("--align-stop-step", type=int, default=None)
    parser.add_argument("--style-dim-dropout", type=float, default=0.25)
    parser.add_argument("--style-dropout", type=float, default=0.1)
    parser.add_argument("--style-dims", type=int, default=7, choices=(7, 8),
                        help="7 style dims, or 8 to include raw MSD Overall")
    parser.add_argument("--style-mask-mode", default="independent",
                        choices=("independent", "structured"),
                        help="structured samples a kept-dim count first, so 0/1/2 dims are common")
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--conv-stride", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--cross-band", type=int, default=128)
    parser.add_argument("--max-bars", type=int, default=128)
    parser.add_argument("--max-audio-tokens", type=int, default=16384)
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--window-bars", type=int, default=8)
    parser.add_argument("--window-layers", type=int, default=2)
    parser.add_argument("--max-windows", type=int, default=256)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    device = resolve_device(args.device)
    start_step = 0
    if args.resume:
        start_step = int(torch.load(args.resume, map_location="cpu", weights_only=False).get("step", 0))
        if start_step >= args.steps:
            raise SystemExit(f"resume step {start_step} >= target steps {args.steps}")
    model = build_model(args).to(device)
    examples = load_examples(args, device, model.conv_stride, model.max_audio_tokens)
    styles = load_style_targets(args.style_targets, args.style_dims)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    generator = torch.Generator(device="cpu").manual_seed(args.seed)
    config = {key: value for key, value in vars(args).items() if key != "out"}
    # Persist architecture values inherited from the warm-start checkpoint. Without this a
    # resumed/generated model can rebuild the wrong stem/position encoding.
    source = args.resume or args.init_ckpt
    if source:
        init_ckpt = torch.load(source, map_location="cpu", weights_only=False)
        init_cfg = init_ckpt.get("config", {})
        for key in ("stem_strides", "rope", "attention", "state_head", "time_embed"):
            if init_cfg.get(key) is not None:
                config[key] = init_cfg[key]
        config["max_bars"] = init_ckpt["state_dict"]["bar_pos.weight"].shape[0]
    config["model_version"] = "v5"
    config["style_dims"] = args.style_dims
    config["style_mask_mode"] = args.style_mask_mode
    config["window_channels"] = 6
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    optimizer.zero_grad(set_to_none=True)
    mask_rng = random.Random(args.seed)
    print(f"training from step {start_step} to {args.steps}", flush=True)
    for step in range(start_step + 1, args.steps + 1):
        example, song = examples[(step - 1) % len(examples)]
        style_values = styles.get(song)
        style = style_mask = None
        if style_values is not None:
            style = torch.tensor([style_values], dtype=torch.float32, device=device)
            n_dims = args.style_dims
            style_mask = torch.ones(1, n_dims, device=device)
            if args.style_mask_mode == "structured":
                # Cover the user-facing cases (nothing / one dim / two dims) much more often
                # than independent 25% dropout would.
                weights = [0.10, 0.20, 0.20, 0.15, 0.10, 0.10, 0.05, 0.05, 0.05]
                k = mask_rng.choices(range(n_dims + 1), weights=weights[:n_dims + 1])[0]
                chosen = set(mask_rng.sample(range(n_dims), k))
                keep = torch.tensor([1.0 if i in chosen else 0.0 for i in range(n_dims)],
                                    device=device)
            else:
                keep = (torch.rand(n_dims, generator=generator) >= args.style_dim_dropout).float().to(device)
            style_mask = style_mask * keep.unsqueeze(0)
            if torch.rand(1, generator=generator) < args.style_dropout:
                style_mask.zero_()
        align = alignment_weight(
            step, start=args.align_start, decay_steps=args.align_decay_steps,
            stop_step=args.align_stop_step,
        )
        teacher_prob = args.plan_teacher_prob
        if args.plan_teacher_final is not None:
            span = args.plan_teacher_steps or args.steps
            fraction = min(step / max(span, 1), 1.0)
            teacher_prob = args.plan_teacher_prob + (
                args.plan_teacher_final - args.plan_teacher_prob
            ) * fraction
        loss = v5_batch_loss(
            model, example, style=style, style_mask=style_mask, device=device,
            band=args.band, enc_band=args.enc_band, plan_weight=args.plan_weight,
            plan_teacher_prob=teacher_prob, plan_dropout=args.plan_dropout,
            align_weight=align, generator=generator,
        )
        if args.log_jsonl:
            record = {"step": step, "loss": float(loss.detach()), "align": align,
                      "teacher_prob": teacher_prob, "lr": optimizer.param_groups[0]["lr"],
                      "style_kept": int(style_mask.sum()) if style_mask is not None else 0}
            with open(args.log_jsonl, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        (loss / args.accum).backward()
        if step % args.accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        if step == start_step + 1 or step % 10 == 0:
            print(f"step {step:5d} loss {float(loss.detach()):.4f} align {align:.4f}", flush=True)
        if args.save_every and step % args.save_every == 0:
            torch.save({"state_dict": model.state_dict(), "config": config, "step": step},
                       out.with_name(out.stem + f"_step{step}" + out.suffix))
    torch.save({"state_dict": model.state_dict(), "config": config, "step": args.steps}, out)
    print("saved", out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
