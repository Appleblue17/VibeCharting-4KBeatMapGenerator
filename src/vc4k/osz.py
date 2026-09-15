"""Package a rendered chart into an `.osz` archive.

An `.osz` is just a zip containing the `.osu` chart plus the audio it references
(and optionally a background image and hitsounds). osu! imports one by
double-clicking it, dragging it onto the game window, or dropping it into the
`Songs` folder.

**Audio compatibility.** The HuggingFace WebDataset's `compressed` variant stores
**Ogg Opus** but names every file `.mp3` (its `original` variant does the same for
non-MP3 sources). osu! stable cannot decode Opus, so such a file imports as a
silent chart. We therefore check the actual container and transcode to a real MP3
with `ffmpeg` when needed, rewriting the chart's `AudioFilename` to match.

The chart written here has already had its online IDs removed by
`goct.render.render_osu`, so importing a generated chart cannot be confused with — or
overwrite — the original beatmap it was derived from.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

AUDIO_RE = re.compile(r"([Aa]udioFilename\s*:\s*)(.+)")


def audio_filename(chart_text: str) -> str:
    match = AUDIO_RE.search(chart_text)
    if not match:
        raise ValueError("chart has no AudioFilename line")
    return match.group(2).strip()


def set_audio_filename(chart_text: str, name: str) -> str:
    return AUDIO_RE.sub(lambda match: match.group(1) + name, chart_text, count=1)


def looks_like_mp3(path: str | Path) -> bool:
    """True if the file starts with an MP3 frame header or ID3 tag."""
    with open(path, "rb") as handle:
        head = handle.read(3)
    if head[:3] == b"ID3":
        return True
    return len(head) >= 2 and head[0] == 0xFF and (head[1] & 0xE0) == 0xE0


def transcode_to_mp3(source: str | Path, destination: str | Path, bitrate: str = "192k") -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            f"{Path(source).name} is not an MP3 and ffmpeg is not installed; "
            "install ffmpeg, or supply a real MP3"
        )
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(source),
         "-b:a", bitrate, str(destination)],
        check=True,
    )


def package_osz(
    chart_path: str | Path,
    source_dir: str | Path,
    out_path: str | Path,
    extra: tuple[str, ...] = (),
) -> Path:
    """Zip `chart_path` and its audio into `out_path`, transcoding the audio if needed.

    `extra` names additional files (background, hitsounds) to include if they
    exist in `source_dir`.
    """
    chart_path = Path(chart_path)
    source_dir = Path(source_dir)
    out_path = Path(out_path)

    text = chart_path.read_text(encoding="utf-8-sig")
    audio_name = audio_filename(text)
    audio_path = source_dir / audio_name
    if not audio_path.exists():
        raise FileNotFoundError(f"audio referenced by the chart not found: {audio_path}")

    with tempfile.TemporaryDirectory() as staging:
        packaged_audio = audio_path
        packaged_name = audio_name
        if not looks_like_mp3(audio_path):
            packaged_name = Path(audio_name).with_suffix(".mp3").name
            packaged_audio = Path(staging) / packaged_name
            transcode_to_mp3(audio_path, packaged_audio)
            text = set_audio_filename(text, packaged_name)

        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(chart_path.name, text)
            archive.write(packaged_audio, arcname=packaged_name)
            for name in extra:
                candidate = source_dir / name
                if candidate.exists():
                    archive.write(candidate, arcname=name)
    return out_path
