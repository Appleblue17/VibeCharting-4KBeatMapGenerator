"""Minimal, dependency-free parser for osu! (`.osu`) files, focused on osu!mania.

Only the parts we need are parsed: `[General]` (Mode), `[Metadata]`,
`[Difficulty]` (CircleSize = key count), `[TimingPoints]` and `[HitObjects]`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

MANIA_MODE = 3
HOLD_TYPE_FLAG = 128


@dataclass(frozen=True)
class TimingPoint:
    """One entry of the `[TimingPoints]` section."""

    time: float          # milliseconds
    beat_length: float   # ms per beat for uninherited points
    meter: int           # beats per measure (time-signature numerator)
    uninherited: bool    # True = red/BPM point, False = green/inherited


@dataclass(frozen=True)
class HitObject:
    x: int
    time: float
    is_hold: bool
    end_time: float | None = None


@dataclass
class Beatmap:
    format_version: int
    mode: int
    keycount: int
    metadata: dict[str, str] = field(default_factory=dict)
    timing_points: list[TimingPoint] = field(default_factory=list)
    hit_objects: list[HitObject] = field(default_factory=list)

    @property
    def uninherited_timing_points(self) -> list[TimingPoint]:
        return [tp for tp in self.timing_points if tp.uninherited]

    @property
    def is_mania(self) -> bool:
        return self.mode == MANIA_MODE

    def column_of(self, obj: HitObject) -> int:
        """Map an object's x coordinate to a mania column in `[0, keycount)`."""
        col = int(obj.x * self.keycount / 512)
        return max(0, min(self.keycount - 1, col))


def _split_sections(text: str) -> tuple[int, dict[str, list[str]]]:
    version = 0
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for raw in text.splitlines():
        line = raw.strip().removeprefix(chr(0xFEFF))
        if not line or line.startswith("//"):
            continue
        if line.startswith("osu file format v"):
            version = int(line[len("osu file format v"):])
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1]
            sections.setdefault(current, [])
            continue
        if current is not None:
            sections[current].append(line)
    return version, sections


def _kv(lines: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in lines:
        if ":" in line:
            key, value = line.split(":", 1)
            out[key.strip()] = value.strip()
    return out


def parse(text: str) -> Beatmap:
    """Parse the contents of a `.osu` file."""
    version, sections = _split_sections(text)
    general = _kv(sections.get("General", []))
    difficulty = _kv(sections.get("Difficulty", []))
    metadata = _kv(sections.get("Metadata", []))

    mode = int(float(general.get("Mode", 0)))
    keycount = int(round(float(difficulty.get("CircleSize", 4))))

    timing_points: list[TimingPoint] = []
    for line in sections.get("TimingPoints", []):
        parts = line.split(",")
        if len(parts) < 2:
            continue
        time = float(parts[0])
        beat_length = float(parts[1])
        meter = int(float(parts[2])) if len(parts) > 2 and parts[2] else 4
        uninherited = True
        if len(parts) > 6 and parts[6]:
            uninherited = int(float(parts[6])) == 1
        timing_points.append(TimingPoint(time, beat_length, meter, uninherited))
    timing_points.sort(key=lambda tp: tp.time)

    hit_objects: list[HitObject] = []
    for line in sections.get("HitObjects", []):
        parts = line.split(",")
        if len(parts) < 5:
            continue
        x = int(float(parts[0]))
        time = float(parts[2])
        type_flags = int(parts[3])
        is_hold = bool(type_flags & HOLD_TYPE_FLAG)
        end_time = None
        if is_hold and len(parts) > 5 and parts[5]:
            end_time = float(parts[5].split(":")[0])
        hit_objects.append(HitObject(x, time, is_hold, end_time))
    hit_objects.sort(key=lambda o: o.time)

    return Beatmap(version, mode, keycount, metadata, timing_points, hit_objects)


def load(path: str | Path) -> Beatmap:
    """Read and parse a `.osu` file from disk (BOM tolerated)."""
    return parse(Path(path).read_text(encoding="utf-8-sig"))

def set_format_version(text: str, version: int) -> str:
    """Return ~~text~~ with its first line rewritten to ~~osu file format v<version>~~.

    osu!(lazer) writes ~~v128~~, osu!(stable) ~~v14~~. The two agree on every field we
    read or write, so this is a header swap.
    """
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if line.strip().removeprefix(chr(0xFEFF)).startswith("osu file format v"):
            lines[index] = f"osu file format v{version}"
            break
    return "\n".join(lines) + "\n"
