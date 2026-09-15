"""Streaming reader for the HuggingFace project-riz/osu-beatmaps WebDataset.

The dataset is a WebDataset tar stream (213k beatmaps / 46k audio tracks). We never download a
whole shard: iter_tar parses the tar incrementally from an HTTP stream and stops as soon as the
requested number of usable charts is found.

A sample is usable when it is osu!mania 4K, parses, has enough notes, and has no key+slot
collisions (tokenizer.count_collisions). Audio in the compressed split is Ogg Opus named .mp3.

The endpoint defaults to https://huggingface.co and honours the standard HF_ENDPOINT environment
variable, so a reachable mirror can be selected without code changes:

    HF_ENDPOINT=https://hf-mirror.com python scripts/fetch_corpus.py --count 20
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

from .osu import parse
from .timing import TimingSchedule, has_sane_timing
from .tokenizer import count_collisions

# HuggingFace endpoint; override with the standard HF_ENDPOINT (e.g. https://hf-mirror.com
# when huggingface.co is unreachable).
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
HF_BASE = "{}/datasets/project-riz/osu-beatmaps/resolve/main".format(HF_ENDPOINT)
USER_AGENT = "vc4k-corpus/0.1 (+https://github.com/VibeCharting)"
AUDIO_EXTENSIONS = {"mp3", "opus", "ogg", "wav", "flac"}
MANIA_MODE = 3
MIN_NOTES = 50
META_KEYS = (
    "beatmap_id",
    "beatmapset_id",
    "artist",
    "title",
    "version",
    "creator",
    "mode",
    "diff_size",
    "difficultyrating",
    "favourite_count",
    "playcount",
    "rating",
    "approved",
    "bpm",
)


def shard_url(index: int, split: str = "compressed") -> str:
    return "{}/{}/data-{:06d}.tar".format(HF_BASE, split, index)


@dataclass
class Sample:
    key: str
    osu_text: str
    audio: bytes
    audio_name: str
    meta: dict = field(default_factory=dict)

    @property
    def beatmap_id(self):
        return self.meta.get("beatmap_id")

    @property
    def beatmapset_id(self):
        return self.meta.get("beatmapset_id")

    @property
    def difficulty(self) -> float:
        return float(self.meta.get("difficultyrating") or 0.0)

    @property
    def folder_name(self) -> str:
        return "{}_{}".format(self.beatmapset_id, self.beatmap_id)


def _read_exact(stream, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            raise EOFError("stream ended mid-record")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def iter_tar(stream):
    """Yield (path, data) for each regular file in a tar byte stream (PAX aware)."""
    pax: dict[str, str] = {}
    while True:
        header = stream.read(512)
        if not header or len(header) < 512 or header == b"\0" * 512:
            return
        name = header[0:100].split(b"\0")[0].decode("utf-8", "replace")
        size_field = header[124:136].split(b"\0")[0].strip()
        try:
            size = int(size_field, 8) if size_field else 0
        except ValueError:
            size = 0
        typeflag = header[156:157]
        try:
            data = _read_exact(stream, size)
        except EOFError:
            return
        padding = (512 - size % 512) % 512
        if padding:
            try:
                _read_exact(stream, padding)
            except EOFError:
                pass
        if typeflag in (b"x", b"g"):
            # PAX records are "<length> <key>=<value>"; drop the length prefix.
            for line in data.decode("utf-8", "replace").splitlines():
                rest = line.split(" ", 1)[1] if " " in line else line
                if "=" in rest:
                    key, value = rest.split("=", 1)
                    pax[key] = value
            continue
        path = pax.get("path", name)
        pax = {}
        if typeflag in (b"0", b"\0", b" "):
            yield path, data


def _split_key(path: str):
    base = path.rsplit("/", 1)[-1]
    if "." not in base:
        return base, ""
    stem, _, ext = base.rpartition(".")
    return stem, ext.lower()


def audio_filename(content: str) -> str:
    match = re.search(r"[Aa]udioFilename:\s*(.+)", content)
    return match.group(1).strip() if match else "audio.mp3"


def is_usable(osu_text: str, meta: dict, *, min_notes: int = MIN_NOTES) -> bool:
    """osu!mania 4K, parseable, enough notes, no key+slot collisions."""
    if meta.get("mode") != MANIA_MODE or int(meta.get("diff_size") or 0) != 4:
        return False
    if not osu_text or "osu file format" not in osu_text:
        return False
    beatmap = parse(osu_text)
    if not beatmap.is_mania or beatmap.keycount != 4:
        return False
    if len(beatmap.hit_objects) < min_notes or not beatmap.uninherited_timing_points:
        return False
    schedule = TimingSchedule.from_beatmap(beatmap)
    if not has_sane_timing(schedule):
        return False
    return count_collisions(beatmap, schedule) == 0


def samples_from_json(json_bytes: bytes, audio: bytes, key: str, *, min_notes: int = MIN_NOTES):
    """Turn one WebDataset JSON + audio pair into usable Samples."""
    try:
        payload = json.loads(json_bytes)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return
    for meta in payload.get("beatmaps", []):
        content = meta.get("content")
        if not content or not is_usable(content, meta, min_notes=min_notes):
            continue
        yield Sample(
            key=key,
            osu_text=content,
            audio=audio,
            audio_name=audio_filename(content),
            meta=meta,
        )


def iter_shard(
    url: str,
    *,
    limit: int | None = None,
    min_notes: int = MIN_NOTES,
    timeout: float = 180.0,
):
    """Stream one shard and yield usable Samples, pairing JSON with audio by key."""
    yielded = 0
    pending: dict[str, bytes] = {}
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for path, data in iter_tar(response):
            stem, ext = _split_key(path)
            if ext == "json":
                pending[stem] = data
            elif ext in AUDIO_EXTENSIONS:
                json_bytes = pending.pop(stem, None)
                if json_bytes is None:
                    continue
                for sample in samples_from_json(json_bytes, data, stem, min_notes=min_notes):
                    yield sample
                    yielded += 1
                    if limit is not None and yielded >= limit:
                        return


def save_sample(sample: Sample, root: str | Path) -> Path:
    """Write a sample as root/<setid>_<beatmapid>/{audio, <id>.osu, meta.json}."""
    folder = Path(root) / sample.folder_name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / sample.audio_name).write_bytes(sample.audio)
    (folder / "{}.osu".format(sample.beatmap_id)).write_text(sample.osu_text, encoding="utf-8")
    keep = {key: sample.meta.get(key) for key in META_KEYS}
    (folder / "meta.json").write_text(
        json.dumps(keep, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return folder


def fetch_corpus(
    root: str | Path,
    *,
    count: int = 10,
    shard_start: int = 0,
    max_shards: int = 4,
    min_notes: int = MIN_NOTES,
    skip_existing: bool = True,
    log=print,
) -> int:
    """Stream shards into root until count usable samples are saved; returns the number saved."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    saved = 0
    for index in range(shard_start, shard_start + max_shards):
        if saved >= count:
            break
        url = shard_url(index)
        log("shard {}".format(url))
        try:
            for sample in iter_shard(url, min_notes=min_notes):
                folder = root / sample.folder_name
                chart = folder / "{}.osu".format(sample.beatmap_id)
                if skip_existing and chart.exists():
                    continue
                save_sample(sample, root)
                saved += 1
                log("  {}/{}  {} - {} [{}] star={}".format(
                    saved, count, sample.meta.get("artist"), sample.meta.get("title"),
                    sample.meta.get("version"), sample.difficulty))
                if saved >= count:
                    break
        except Exception as error:
            log("  shard {} failed: {}".format(index, error))
    return saved
