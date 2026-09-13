"""Per-song preprocessing built on GOCT's own code (Stage 0).

GOCT's preprocessing modules use flat, top-level imports, so we add their
directories to `sys.path` and import them directly rather than trying to make
them a package.

Two compatibility shims are needed, because GOCT targets numpy 1.x and we run
numpy 2.x:

- `np.AxisError` was removed (it now lives at `np.exceptions.AxisError`).
  GOCT catches it in both `make_similarity_matrix.py` and `h5pyize_dataset.py`,
  so the `except` clause itself raises `AttributeError`.

**Timing-only charts.** GOCT's `osu_to_ddc` needs hit objects (it indexes
`notes[-1]` and looks up the chart author), so it cannot parse metadata-only
`.osu` files. But the model never sees the notes — it only needs timing and a
difficulty scalar. For charts with an empty `[HitObjects]` section we therefore
build the same intermediate JSON ourselves (reusing GOCT's own timing helpers),
and derive the beat-to-sample map from the audio duration instead of the notes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .goct_bridge import GOCT_ROOT
from .osu import load, set_format_version

_PREPROCESS_DIRS = (
    "osu-to-ddc/osutoddc/converter",
    "1_preindex_similarity_matrix",
    "2_generate_dataset",
)


def _ensure_numpy_compat() -> None:
    if not hasattr(np, "AxisError"):
        np.AxisError = np.exceptions.AxisError  # type: ignore[attr-defined]


def _add_paths() -> None:
    for sub in _PREPROCESS_DIRS:
        path = str(GOCT_ROOT / sub)
        if path not in sys.path:
            sys.path.append(path)


def _modules():
    _ensure_numpy_compat()
    _add_paths()
    import osutoddc  # type: ignore[import-not-found]
    from h5pyize_dataset import make_mel_for_whole_file  # type: ignore[import-not-found]
    from make_similarity_matrix import (  # type: ignore[import-not-found]
        get_beat_to_sample_map,
        make_beatwise_similarity_matrix_and_beat_to_sample_map,
    )
    return (
        osutoddc,
        make_beatwise_similarity_matrix_and_beat_to_sample_map,
        get_beat_to_sample_map,
        make_mel_for_whole_file,
    )


def resolve_audio(ddc: dict, osu_path: Path) -> Path:
    music_fp = ddc["music_fp"]
    if music_fp.startswith("/") or (len(music_fp) > 1 and music_fp[1] == ":"):
        return Path(music_fp)
    return osu_path.parent / music_fp


def beats_at_offset_time(bpms: list, t_ms: float) -> float:
    """Beats elapsed at `t_ms`, where t=0 is the first (dragged) timing point."""
    elapsed = 0.0
    beats = 0.0
    for i, (beat, bpm) in enumerate(bpms):
        ms_per_beat = 60000.0 / bpm
        if i + 1 >= len(bpms):
            return beats + (t_ms - elapsed) / ms_per_beat
        span_ms = (bpms[i + 1][0] - beat) * ms_per_beat
        if t_ms < elapsed + span_ms:
            return beats + (t_ms - elapsed) / ms_per_beat
        elapsed += span_ms
        beats = bpms[i + 1][0]
    return beats


def _timing_only_ddc(osu_path: Path, difficulty: float | None) -> dict:
    osutoddc, _, _, _ = _modules()
    osu_dict = osutoddc.parse_osu_file(str(osu_path))
    offset = osutoddc.drag_timingpoint_to_before_0(osu_dict)
    bpms, _bars = osutoddc.fill_bpms_and_offset(osu_dict, offset)
    return {
        "title": osutoddc.fill_title(osu_dict),
        "artist": osutoddc.fill_artist(osu_dict),
        "stops": [],
        "sm_fp": str(osu_path),
        "music_fp": osutoddc.fill_music_fp(osu_dict),
        "pack": "osumania",
        "offset": offset,
        "bpms": bpms,
        "charts": [{
            "notes": [],
            "difficulty_coarse": "Normal",
            "difficulty_fine": 2.0 if difficulty is None else float(difficulty),
            "type": "dance-single",
            "desc_or_author": "timing-only",
        }],
        "bar_to_beat": [],
    }


def _timing_only_beat_map(ddc: dict, osu_path: Path) -> list:
    _, _, get_beat_to_sample_map, _ = _modules()
    import soundfile as sf  # noqa: PLC0415

    info = sf.info(str(resolve_audio(ddc, osu_path)))
    duration_ms = 1000.0 * info.frames / info.samplerate
    padded_ms = duration_ms + abs(ddc["offset"])
    total_beats = beats_at_offset_time(ddc["bpms"], padded_ms)
    return get_beat_to_sample_map(
        bpms=ddc["bpms"],
        sr=info.samplerate,
        make_until=float(int(total_beats)),
    )




def apply_difficulty(ddc: dict, difficulty: float | None) -> dict:
    """Apply a difficulty override in place, if one was given."""
    if difficulty is not None:
        ddc["charts"][0]["difficulty_fine"] = float(difficulty)
    return ddc


def goct_compatible_copy(osu_path: Path, version: int) -> tuple[Path, bool]:
    """GOCT\u2019s parser accepts only v14; return a v14 copy when needed.

    Returns ~~(path, is_temporary)~~. The caller must delete a temporary copy.
    """
    if version == 14:
        return osu_path, False
    normalized = set_format_version(osu_path.read_text(encoding="utf-8-sig"), 14)
    temporary = osu_path.with_name(f".{osu_path.stem}.goct-v14.osu")
    temporary.write_text(normalized, encoding="utf-8")
    return temporary, True


def preprocess_sample(
    osu_path: str | Path,
    force: bool = False,
    difficulty: float | None = None,
) -> dict:
    """Convert one `.osu` and compute its beat map and mel spectrogram.

    Writes `<name>.osu.json` and `<name>.osu.json.beat.json` beside the input
    (GOCT's own intermediate format), and returns them with the mel spectrogram.
    Charts with no hit objects take the timing-only path.
    """
    osu_path = Path(osu_path)
    json_path = osu_path.with_suffix(osu_path.suffix + ".json")
    beat_path = Path(str(json_path) + ".beat.json")

    beatmap = load(osu_path)
    timing_only = not beatmap.hit_objects

    goct_path, is_temporary = goct_compatible_copy(osu_path, beatmap.format_version)
    try:
        if force or not json_path.exists():
            if timing_only:
                ddc = _timing_only_ddc(goct_path, None)
            else:
                osutoddc, _, _, _ = _modules()
                ddc = osutoddc.osu_to_ddc(str(goct_path))
            json_path.write_text(json.dumps(ddc), encoding="utf-8")
        else:
            ddc = json.loads(json_path.read_text(encoding="utf-8", errors="replace"))
    finally:
        if is_temporary:
            goct_path.unlink(missing_ok=True)

    # A difficulty override is a run-time input, so apply it on every call — including when
    # the cached JSON was reused — and keep it out of the cache.
    apply_difficulty(ddc, difficulty)

    if force or not beat_path.exists():
        if timing_only:
            beat_to_sample_map = _timing_only_beat_map(ddc, osu_path)
        else:
            _, make_bmap, _, _ = _modules()
            _, beat_to_sample_map = make_bmap(str(json_path))
        beat_path.write_text(
            json.dumps({"beat_to_sample_map": beat_to_sample_map, "use_bars": None}),
            encoding="utf-8",
        )

    _, _, _, make_mel = _modules()
    mel = make_mel(str(json_path))
    return {
        "ddc": ddc,
        "json_path": json_path,
        "mel": mel,
        "timing_only": timing_only,
    }
