"""Inference-time chart repairs.

The first pass only enforces same-column minimum gaps:

- tap -> next same-column note
- hold tail -> next same-column note

A too-close note is moved to another column at the same beat when possible, otherwise removed.
Holds are never moved; an illegal hold is removed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .osu_writer import COLUMNS, Note
from .timing import TimingSchedule


def min_gap_ms(star: float) -> float:
    """Human p1-ish same-column gap threshold, in milliseconds."""
    return max(30.0, min(100.0, 105.0 - 9.0 * float(star)))


@dataclass
class MinGapAction:
    kind: str
    beat: float
    column: int
    gap_ms: float
    reason: str
    to_column: int | None = None


@dataclass
class MinGapReport:
    threshold_ms: float
    checked: int = 0
    moved: int = 0
    removed: int = 0
    overlaps: int = 0
    actions: list[MinGapAction] = field(default_factory=list)

    def summary(self) -> str:
        return (
            "threshold={:.1f}ms checked={} moved={} removed={} overlaps={}".format(
                self.threshold_ms, self.checked, self.moved, self.removed, self.overlaps
            )
        )


def repair_min_gaps(
    notes: list[Note],
    schedule: TimingSchedule,
    star: float,
    *,
    threshold_ms: float | None = None,
    prefer_move: bool = True,
    tail_margin_ms: float = 0.0,
) -> tuple[list[Note], MinGapReport]:
    """Repair same-column minimum gaps.

    Notes are processed in beat order. For a violation, a tap is moved to another column at the
    same beat when a safe column exists; otherwise it is dropped. Holds are never moved, so a
    violating hold is dropped. Returns the repaired notes and a report for logging/tests.
    """
    threshold = float(min_gap_ms(star) if threshold_ms is None else threshold_ms)
    report = MinGapReport(threshold_ms=threshold)
    ordered = sorted(notes, key=lambda note: (note.beat, note.column))
    last: dict[int, Note] = {}
    out: list[Note] = []
    time_cache: dict[float, float] = {}

    def time_at(beat: float) -> float:
        value = time_cache.get(beat)
        if value is None:
            value = float(schedule.time_at(beat))
            time_cache[beat] = value
        return value

    def target_column(note: Note) -> int | None:
        for column in sorted(range(COLUMNS), key=lambda c: (abs(c - note.column), c)):
            if column == note.column:
                continue
            previous = last.get(column)
            if previous is not None:
                if note.beat <= previous.beat + 1e-9:
                    continue
                if previous.is_hold and previous.end_beat is not None and previous.end_beat > note.beat + 1e-9:
                    continue
                if previous.is_hold:
                    gap = time_at(note.beat) - time_at(previous.end_beat)
                    limit = threshold + tail_margin_ms
                else:
                    gap = time_at(note.beat) - time_at(previous.beat)
                    limit = threshold
                if gap + 1e-9 < limit:
                    continue
            return column
        return None

    for note in ordered:
        report.checked += 1
        previous = last.get(note.column)
        violation = False
        gap = 0.0
        reason = "tap_gap"
        if previous is not None:
            if note.beat <= previous.beat + 1e-9:
                violation = True
                gap = 0.0
                reason = "duplicate"
                report.overlaps += 1
            elif previous.is_hold and previous.end_beat is not None and note.beat < previous.end_beat - 1e-9:
                violation = True
                gap = time_at(note.beat) - time_at(previous.end_beat)
                reason = "inside_hold"
                report.overlaps += 1
            else:
                if previous.is_hold:
                    gap = time_at(note.beat) - time_at(previous.end_beat)
                    limit = threshold + tail_margin_ms
                    reason = "hold_tail_gap"
                else:
                    gap = time_at(note.beat) - time_at(previous.beat)
                    limit = threshold
                    reason = "tap_gap"
                if gap + 1e-9 < limit:
                    violation = True

        if not violation:
            last[note.column] = note
            out.append(note)
            continue

        moved = False
        target = target_column(note) if prefer_move and not note.is_hold else None
        if target is not None:
            old_column = note.column
            note.column = target
            last[target] = note
            report.moved += 1
            report.actions.append(MinGapAction(
                kind="moved", beat=note.beat, column=old_column,
                gap_ms=gap, reason=reason, to_column=target,
            ))
            out.append(note)
            moved = True
        if not moved:
            report.removed += 1
            report.actions.append(MinGapAction(
                kind="removed", beat=note.beat, column=note.column,
                gap_ms=gap, reason=reason,
            ))

    return sorted(out, key=lambda note: (note.beat, note.column)), report
