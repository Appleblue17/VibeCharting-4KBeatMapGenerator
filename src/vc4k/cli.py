"""Command-line interface for the VC4K generator."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .inference import ChartGenerator, GenerateRequest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vc4k", description="Generate a 4K osu!mania chart")
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="generate one chart")
    src = gen.add_mutually_exclusive_group(required=True)
    src.add_argument("--audio", type=Path, help="audio file; requires --bpm")
    src.add_argument("--osu", type=Path, help="source .osu chart, reuses its timing/audio")
    gen.add_argument("--star", type=float, required=True, help="requested osu star rating")
    gen.add_argument("--out", type=Path, required=True, help="output .osz (or .osu)")
    gen.add_argument("--bpm", type=float, default=None, help="constant BPM for audio mode")
    gen.add_argument("--offset-ms", type=float, default=0.0,
                     help="first beat offset in milliseconds for audio mode")
    gen.add_argument("--meter", type=int, default=4)
    gen.add_argument("--title", default=None)
    gen.add_argument("--artist", default=None)
    gen.add_argument("--creator", default="VC4K")
    gen.add_argument("--version", default=None)
    gen.add_argument("--ckpt", type=Path, default=Path("exports/models/v5_stage2.pt"))
    gen.add_argument("--device", default="auto")
    gen.add_argument("--seed", type=int, default=0)
    gen.add_argument("--temperature", type=float, default=1.0)
    gen.add_argument("--top-k", type=int, default=0)
    gen.add_argument("--style", default=None,
                     help="comma-separated style values; _ leaves a dimension blank")
    gen.add_argument("--repair-min-gap", action=argparse.BooleanOptionalAction, default=True)
    gen.add_argument("--min-gap-ms", type=float, default=None)
    gen.add_argument("--bar-gate", type=float, default=0.5,
                     help="minimum row position in a non-empty bar before BAR may close it; "
                          "0 disables the early-BAR guard")
    gen.add_argument("--bar-gate-min-rows", type=int, default=1,
                     help="only gate bars that already have at least this many rows")
    gen.add_argument("--max-hold-beats", type=float, default=32.0)
    gen.add_argument("--work-dir", type=Path, default=None)
    gen.add_argument("--keep-work-dir", action="store_true")
    gen.add_argument("--json", action="store_true", help="machine-readable result")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command != "generate":
        return 2
    try:
        request = GenerateRequest(
            star=args.star,
            audio=args.audio,
            chart=args.osu,
            bpm=args.bpm,
            offset_ms=args.offset_ms,
            meter=args.meter,
            title=args.title,
            artist=args.artist,
            creator=args.creator,
            version=args.version,
            seed=args.seed,
            temperature=args.temperature,
            top_k=args.top_k,
            style=args.style,
            repair_min_gap=args.repair_min_gap,
            min_gap_ms=args.min_gap_ms,
            bar_gate=args.bar_gate,
            bar_gate_min_rows=args.bar_gate_min_rows,
            max_hold_beats=args.max_hold_beats,
            output=args.out,
            work_dir=args.work_dir,
            device=args.device,
            keep_work_dir=args.keep_work_dir,
        )
        generator = ChartGenerator(args.ckpt, args.device)
        result = generator.generate(request)
    except Exception as error:
        print("vc4k: error: {}".format(error), file=sys.stderr)
        return 2

    payload = {
        "output": str(result.output),
        "mode": result.mode,
        "notes": result.notes,
        "bars": result.bars,
        "requested_star": result.requested_star,
        "estimated_star": result.estimated_star,
        "repair": None if result.gap_report is None else result.gap_report.summary(),
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print("wrote", result.output)
        print("mode", result.mode, "bars", result.bars, "notes", result.notes)
        print("requested star", result.requested_star, "estimated star", result.estimated_star)
        if result.gap_report is not None:
            print("gap repair", result.gap_report.summary())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
