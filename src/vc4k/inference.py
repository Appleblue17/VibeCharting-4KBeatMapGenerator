"""Product-facing inference pipeline for v5/v7 checkpoints.

Two input modes share one path:

- audio + constant BPM/offset: build a minimal 4K chart skeleton
- source .osu: reuse its timing/audio and override the requested star

The pipeline starts at the audio beginning (bar 0 of the provided timing), not at the
source chart's first note.
"""
from __future__ import annotations

import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .audio import log_mel_for_song
from .dataset import bar_slot_spans, crop_mel
from .model import load_state
from .osu import load, set_format_version
from .osu_writer import notes_to_hitobject_lines, replace_hitobjects, strip_online_ids
from .osz import looks_like_mp3, package_osz, transcode_to_mp3
from .repair import MinGapReport, repair_min_gaps
from .samples import find_audio, parse_stem_strides
from .timing import TimingSchedule
from .tokenizer import R, decode_notes, first_audible_bar, from_ids
from .train import resolve_device
from .v5 import V5Model


@dataclass
class GenerateRequest:
    star: float
    audio: Path | None = None
    chart: Path | None = None
    bpm: float | None = None
    offset_ms: float = 0.0
    meter: int = 4
    title: str | None = None
    artist: str | None = None
    creator: str = "VC4K"
    version: str | None = None
    seed: int = 0
    temperature: float = 1.0
    top_k: int = 0
    style: str | None = None
    repair_min_gap: bool = True
    min_gap_ms: float | None = None
    bar_gate: float = 0.5
    bar_gate_min_rows: int = 1
    max_hold_beats: float = 32.0
    output: Path | None = None
    work_dir: Path | None = None
    device: str = "auto"
    keep_work_dir: bool = False

    def validate(self) -> None:
        if bool(self.audio) == bool(self.chart):
            raise ValueError("provide exactly one of audio or chart")
        if self.audio and (self.bpm is None or self.bpm <= 0):
            raise ValueError("audio mode requires a positive --bpm")
        if not 0.1 <= float(self.star) <= 12.0:
            raise ValueError("star must be between 0.1 and 12.0")
        if self.meter < 1 or self.meter > 16:
            raise ValueError("meter must be between 1 and 16")
        if not 0.0 <= float(self.bar_gate) < 1.0:
            raise ValueError("bar_gate must be in [0, 1)")
        if int(self.bar_gate_min_rows) < 0:
            raise ValueError("bar_gate_min_rows must be >= 0")


@dataclass
class GenerateResult:
    output: Path
    osu_path: Path
    mode: str
    notes: int
    bars: int
    requested_star: float
    estimated_star: float | None
    gap_report: MinGapReport | None = None
    warnings: list[str] = field(default_factory=list)


def _clean_metadata(value: str) -> str:
    return value.replace("\r", " ").replace("\n", " ").strip()


def build_skeleton(
    audio_name: str,
    bpm: float,
    offset_ms: float,
    star: float,
    *,
    title: str,
    artist: str,
    creator: str,
    meter: int = 4,
    version: str | None = None,
) -> str:
    """A minimal 4K mania chart with one timing point and no notes."""
    if bpm <= 0:
        raise ValueError("bpm must be positive")
    beat_ms = 60000.0 / float(bpm)
    version = version or "VC4K {:.2f} star".format(star)
    return "\n".join([
        "osu file format v14",
        "",
        "[General]",
        "AudioFilename: " + audio_name,
        "AudioLeadIn: 0",
        "PreviewTime: -1",
        "Countdown: 0",
        "SampleSet: Soft",
        "StackLeniency: 0.7",
        "Mode: 3",
        "LetterboxInBreaks: 0",
        "SpecialStyle: 0",
        "WidescreenStoryboard: 1",
        "",
        "[Editor]",
        "DistanceSpacing: 1",
        "BeatDivisor: 4",
        "GridSize: 4",
        "TimelineZoom: 1",
        "",
        "[Metadata]",
        "Title:" + _clean_metadata(title),
        "TitleUnicode:" + _clean_metadata(title),
        "Artist:" + _clean_metadata(artist),
        "ArtistUnicode:" + _clean_metadata(artist),
        "Creator:" + _clean_metadata(creator),
        "Version:" + _clean_metadata(version),
        "Source:",
        "Tags:vc4k generated",
        "BeatmapID:0",
        "BeatmapSetID:-1",
        "",
        "[Difficulty]",
        "HPDrainRate:7",
        "CircleSize:4",
        "OverallDifficulty:8",
        "ApproachRate:5",
        "SliderMultiplier:1.4",
        "SliderTickRate:1",
        "",
        "[Events]",
        "//Background and Video events",
        "//Break Periods",
        "//Storyboard Layer 0 (Background)",
        "",
        "[TimingPoints]",
        "{:.3f},{:.6f},{},2,0,100,1,0".format(float(offset_ms), beat_ms, int(meter)),
        "",
        "[HitObjects]",
        "",
    ])


def _parse_style(value: str | None, n_dims: int):
    if not value:
        return None, None
    parts = [part.strip() for part in value.split(",")]
    if len(parts) != n_dims:
        raise ValueError("style must have {} comma-separated values".format(n_dims))
    values, mask = [], []
    for part in parts:
        if part in ("", "_", "?"):
            values.append(0.0)
            mask.append(0.0)
        else:
            values.append(float(part))
            mask.append(1.0)
    return values, mask


def _replace_metadata(text: str, key: str, value: str) -> str:
    pattern = r"(?m)^" + re.escape(key) + r":.*$"
    return re.sub(pattern, lambda _: key + ":" + _clean_metadata(value), text)


def _estimated_star(path: Path) -> float | None:
    try:
        from rosu_pp_py import Beatmap, Difficulty
        return float(Difficulty().calculate(Beatmap(path=str(path))).stars)
    except Exception:
        return None


class ChartGenerator:
    """Loads a checkpoint once and serves repeated product requests."""

    def __init__(self, checkpoint: str | Path, device: str = "auto"):
        self.checkpoint = Path(checkpoint)
        self.device = resolve_device(device)
        checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        config = checkpoint.get("config", {})
        state = checkpoint["state_dict"]
        stem_strides = parse_stem_strides(config.get("stem_strides"))
        if stem_strides is None and "stem.net.3.conv.weight" in state:
            stem_strides = (1, 2, 2, 2)
        rope = config.get("rope")
        if rope is None:
            rope = "enc_pos.weight" not in state
        model = V5Model(
            n_mels=80, d_model=config.get("d_model", 256), nhead=4,
            enc_layers=config.get("layers", 6), dec_layers=config.get("layers", 6),
            conv_stride=config.get("conv_stride", 8),
            stem_strides=stem_strides,
            dropout=0.0, max_bars=state["bar_pos.weight"].shape[0],
            max_audio_tokens=(state["enc_pos.weight"].shape[0] if "enc_pos.weight" in state
                              else config.get("max_audio_tokens", 16384)),
            max_tokens=(state["dec_pos.weight"].shape[0] if "dec_pos.weight" in state
                        else config.get("max_tokens", 16384)),
            cross_band=config.get("cross_band", 128), rope=bool(rope),
            state_head="joint", time_embed=True, plan_window_bars=0,
            window_bars=config.get("window_bars", 8),
            window_channels=config.get("window_channels", 6),
            window_layers=config.get("window_layers", 2),
            max_windows=config.get("max_windows", 256),
            style_dims=config.get("style_dims", 7),
        )
        load_state(model, state)
        model.to(self.device).eval()
        self.model = model
        self.config = config
        self.n_params = sum(p.numel() for p in model.parameters())

    def _prepare_input(self, request: GenerateRequest, work_dir: Path) -> tuple[Path, Path, str]:
        """Return (chart_path, audio_dir, mode)."""
        if request.audio is not None:
            source_audio = Path(request.audio)
            if not source_audio.exists():
                raise FileNotFoundError("audio file not found: {}".format(source_audio))
            packaged_audio = work_dir / "audio.mp3"
            if looks_like_mp3(source_audio):
                shutil.copy2(source_audio, packaged_audio)
            else:
                transcode_to_mp3(source_audio, packaged_audio)
            title = request.title or source_audio.stem
            artist = request.artist or "Unknown"
            text = build_skeleton(
                "audio.mp3", float(request.bpm), float(request.offset_ms), request.star,
                title=title, artist=artist, creator=request.creator,
                meter=request.meter, version=request.version,
            )
            chart_path = work_dir / "input.osu"
            chart_path.write_text(text, encoding="utf-8")
            return chart_path, work_dir, "audio"

        chart_path = Path(request.chart)
        if not chart_path.exists():
            raise FileNotFoundError("chart file not found: {}".format(chart_path))
        return chart_path, chart_path.parent, "chart"

    def generate(
        self,
        request: GenerateRequest,
        progress: Callable[[str], None] | None = None,
    ) -> GenerateResult:
        request.validate()
        def report(message: str) -> None:
            if progress is not None:
                progress(message)

        output = Path(request.output) if request.output is not None else None
        if output is None:
            raise ValueError("output is required")
        if not output.suffix:
            output = output.with_suffix(".osz")
        output.parent.mkdir(parents=True, exist_ok=True)

        owns_workdir = request.work_dir is None
        work_dir = Path(request.work_dir or tempfile.mkdtemp(prefix="vc4k-"))
        work_dir.mkdir(parents=True, exist_ok=True)
        try:
            report("preparing input")
            chart_path, audio_dir, mode = self._prepare_input(request, work_dir)
            beatmap = load(chart_path)
            if not beatmap.is_mania or beatmap.keycount != 4:
                raise ValueError("only osu!mania 4K charts are supported")
            schedule = TimingSchedule.from_beatmap(beatmap)
            audio = find_audio(audio_dir)
            report("decoding audio and building mel")
            mel, _ = log_mel_for_song(audio, schedule)
            difficulty = float(request.star)
            first = first_audible_bar(schedule, 0)
            last_bar = max(first, schedule.bar_and_beat((len(mel) - 1) / R)[0])
            bar_slots = bar_slot_spans(schedule, first, last_bar)
            crop = crop_mel(mel, schedule, first, last_bar - first + 1)

            style_values, style_mask = _parse_style(request.style, self.model.style_dims)
            style = None if style_values is None else torch.tensor([style_values], device=self.device)
            mask = None if style_mask is None else torch.tensor([style_mask], device=self.device)
            report("generating {} bars".format(len(bar_slots)))
            heads, states = self.model.generate(
                torch.tensor(crop[None], dtype=torch.float32, device=self.device),
                torch.tensor([[difficulty]], dtype=torch.float32, device=self.device),
                bars=len(bar_slots), meter=schedule.meter_of_bar(first),
                band=self.config.get("band", 16), enc_band=self.config.get("enc_band", 64),
                bar_slots=bar_slots, temperature=float(request.temperature),
                top_k=int(request.top_k), seed=int(request.seed),
                max_hold_beats=request.max_hold_beats if request.max_hold_beats > 0 else None,
                style=style, style_mask=mask,
                bar_gate=float(request.bar_gate),
                bar_gate_min_rows=int(request.bar_gate_min_rows),
            )
            notes = list(decode_notes(from_ids(heads, states), schedule, first_bar=first))
            gap_report = None
            if request.repair_min_gap:
                report("repairing same-column gaps")
                notes, gap_report = repair_min_gaps(
                    notes, schedule, difficulty, threshold_ms=request.min_gap_ms,
                )

            text = replace_hitobjects(
                chart_path.read_text(encoding="utf-8-sig"),
                notes_to_hitobject_lines(notes, schedule),
            )
            text = strip_online_ids(text)
            if request.version:
                text = _replace_metadata(text, "Version", request.version)
            elif mode == "chart":
                text = _replace_metadata(text, "Version", "VC4K {:.2f} star".format(difficulty))
            if request.creator:
                text = _replace_metadata(text, "Creator", request.creator)
            if request.title:
                text = _replace_metadata(text, "Title", request.title)
                text = _replace_metadata(text, "TitleUnicode", request.title)
            if request.artist:
                text = _replace_metadata(text, "Artist", request.artist)
                text = _replace_metadata(text, "ArtistUnicode", request.artist)

            report("packaging osz")
            osu_out = work_dir / "output.osu"
            osu_out.write_text(text, encoding="utf-8")
            if output.suffix.lower() == ".osu":
                shutil.copy2(osu_out, output)
            else:
                package_osz(osu_out, audio_dir, output)
            estimated = _estimated_star(output if output.suffix.lower() == ".osu" else osu_out)
            return GenerateResult(
                output=output, osu_path=osu_out, mode=mode, notes=len(notes),
                bars=len(bar_slots), requested_star=difficulty,
                estimated_star=estimated, gap_report=gap_report,
            )
        finally:
            if owns_workdir and not request.keep_work_dir:
                shutil.rmtree(work_dir, ignore_errors=True)
