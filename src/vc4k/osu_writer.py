"""Write notes into an osu!mania `.osu` file.

A `Note` is a musical event (beat position, column, optional hold end). These helpers turn
notes into hit-object lines, splice them into a source chart, and strip the online IDs so an
imported chart cannot overwrite the beatmap it was derived from. This is shared by our
tokenizer and by the Stage 0 GOCT renderer.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .timing import TimingSchedule

COLUMNS = 4
COLUMN_SPACING = 512 // COLUMNS  # x = 64, 192, 320, 448


@dataclass
class Note:
    beat: float
    column: int
    is_hold: bool = False
    end_beat: float | None = None

    def __post_init__(self) -> None:
        if self.end_beat is None:
            self.end_beat = self.beat


def note_to_hitobject(note: Note, schedule: TimingSchedule) -> str:
    x = note.column * COLUMN_SPACING + COLUMN_SPACING // 2
    time_ms = schedule.time_at(note.beat)
    if note.is_hold:
        end_ms = schedule.time_at(note.end_beat)
        return f"{x},192,{round(time_ms)},128,0,{round(end_ms)}:0:0:0:0:"
    return f"{x},192,{round(time_ms)},1,0,0:0:0:0:"


def notes_to_hitobject_lines(notes: list[Note], schedule: TimingSchedule) -> list[str]:
    ordered = sorted(notes, key=lambda n: (n.beat, n.column))
    return [note_to_hitobject(note, schedule) for note in ordered]


_ONLINE_ID_RE = re.compile(r"^\s*Beatmap(Set)?ID\s*:", re.IGNORECASE)


def strip_online_ids(text: str) -> str:
    """Drop `BeatmapID`/`BeatmapSetID` so an import cannot overwrite the source map."""
    return "\n".join(
        line for line in text.splitlines() if not _ONLINE_ID_RE.match(line)
    ) + "\n"


def replace_hitobjects(source: str, hitobject_lines: list[str]) -> str:
    """Return `source` with its `[HitObjects]` section replaced."""
    lines = source.splitlines()
    out: list[str] = []
    replaced = False
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.strip() == "[HitObjects]":
            replaced = True
            out.append(line)
            out.extend(hitobject_lines)
            index += 1
            while index < len(lines):
                stripped = lines[index].strip()
                if stripped.startswith("[") and stripped.endswith("]"):
                    break
                index += 1
            continue
        out.append(line)
        index += 1

    if not replaced:
        out.extend(["", "[HitObjects]", *hitobject_lines])
    return "\n".join(out) + "\n"
