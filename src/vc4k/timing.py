"""Musical time: convert between milliseconds, beats and bars.

Timing comes from the beatmap's uninherited timing points. Following GOCT and
the osu! editor convention, each uninherited timing point starts a new bar, and
the first one defines beat 0.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

from .osu import Beatmap


@dataclass(frozen=True)
class TimingSection:
    start_time: float
    ms_per_beat: float
    meter: int
    start_beat: float
    start_bar: int


def _roundup(x: float, eps: float = 1e-3) -> int:
    """Round up to the next integer unless already (nearly) an integer."""
    if abs(int(x) - x) < eps:
        return int(x)
    return int(x) + 1


class TimingSchedule:
    """A piecewise-constant BPM/meter map with beat and bar conversion."""

    def __init__(self, sections: list[TimingSection]):
        if not sections:
            raise ValueError("TimingSchedule needs at least one section")
        self.sections = tuple(sections)
        self._start_times = [s.start_time for s in self.sections]
        self._start_beats = [s.start_beat for s in self.sections]
        self._start_bars = [s.start_bar for s in self.sections]

    @classmethod
    def from_beatmap(cls, beatmap: Beatmap) -> "TimingSchedule":
        points = beatmap.uninherited_timing_points
        if not points:
            raise ValueError("beatmap has no uninherited timing points")

        sections = [
            TimingSection(points[0].time, points[0].beat_length, points[0].meter, 0.0, 0)
        ]
        start_beat = 0.0
        start_bar = 0
        for prev, point in zip(points, points[1:]):
            delta_beats = (point.time - prev.time) / prev.beat_length
            start_beat += delta_beats
            start_bar += _roundup(delta_beats / prev.meter)
            sections.append(
                TimingSection(point.time, point.beat_length, point.meter, start_beat, start_bar)
            )
        return cls(sections)

    def section_at_time(self, time: float) -> TimingSection:
        index = bisect_right(self._start_times, time) - 1
        return self.sections[max(0, index)]

    def section_at_beat(self, beat: float) -> TimingSection:
        index = bisect_right(self._start_beats, beat) - 1
        return self.sections[max(0, index)]

    def beat_at(self, time: float) -> float:
        section = self.section_at_time(time)
        return section.start_beat + (time - section.start_time) / section.ms_per_beat

    def time_at(self, beat: float) -> float:
        section = self.section_at_beat(beat)
        return section.start_time + (beat - section.start_beat) * section.ms_per_beat

    def bar_and_beat(self, beat: float) -> tuple[int, float]:
        """Return `(bar, beat_in_bar)` for a musical beat position."""
        section = self.section_at_beat(beat)
        delta = beat - section.start_beat
        bar_offset = int(delta // section.meter)
        return section.start_bar + bar_offset, delta - bar_offset * section.meter

    def bar_start_beat(self, bar: int) -> float:
        """Musical beat at the start of `bar` (inverse of `bar_and_beat`)."""
        index = bisect_right(self._start_bars, bar) - 1
        section = self.sections[max(0, index)]
        return section.start_beat + (bar - section.start_bar) * section.meter

    def meter_of_bar(self, bar: int) -> int:
        """Beats per measure for `bar` (from the governing timing section)."""
        index = bisect_right(self._start_bars, bar) - 1
        return self.sections[max(0, index)].meter


def has_sane_timing(schedule: TimingSchedule, min_beats_per_bar: float = 1.0) -> bool:
    """False when a timing boundary implies a bar shorter than `min_beats_per_bar` beats.

    Every uninherited timing point starts a new bar, so several points packed into one beat
    (BPM-gimmick charts) produce near-zero-length bars and meaningless crops. Such charts are
    rejected by the corpus filter rather than silently trained on.
    """
    for prev, nxt in zip(schedule.sections, schedule.sections[1:]):
        bars = nxt.start_bar - prev.start_bar
        beats = nxt.start_beat - prev.start_beat
        if bars <= 0 or beats <= 0 or beats / bars < min_beats_per_bar:
            return False
    return True
