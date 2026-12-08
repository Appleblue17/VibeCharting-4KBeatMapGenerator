"""Pattern-level repetition metrics for charts and generated token streams.

A row token is ``(gap, columns)``: the gap from the previous row on the 1/48-beat grid and the
sorted active columns.  The gap makes the metric rhythm-aware; columns alone would call two
different rhythms with the same chord order identical.

The top-k n-gram is the most frequent exact sequence of k row tokens.  ``count`` is the number of
window starts, ``coverage`` is the union of the rows those windows cover divided by the chart's row
count.  A single occurrence covers k rows but is not a repetition, so callers that rank severity
should gate on ``count >= min_count`` and use ``repeat_coverage``.

The n-gram only detects periods that divide k and needs ``count`` to reach the threshold, so a
6-row loop repeated 20 times can be missed.  ``tandem_repeats`` scans every period directly and
reports the covered span, the repeat count, and the coverage; use it for loop warnings and loop
cuts.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from .osu import load
from .timing import TimingSchedule
from .tokenizer import HEAD_BAR, HEAD_POS_BASE, NONE, R

RowToken = tuple[int, tuple[int, ...]]


@dataclass(frozen=True)
class RepeatStats:
    """One chart's most frequent k-row pattern."""

    k: int
    pattern: tuple[RowToken, ...]
    count: int
    covered_rows: int
    total_rows: int
    coverage: float
    repeat_coverage: float
    span: int
    starts: tuple[int, ...]


@dataclass(frozen=True)
class TandemRepeat:
    """A periodic run: ``period`` rows repeated over ``span`` rows.

    The k-gram detector only sees a period that divides ``k``; this representation has no such
    constraint, so it catches short motifs (2-8 rows) and long motifs with only a few repeats.
    """

    period: int
    span: int
    repeats: float
    coverage: float
    start: int
    end: int
    covered_rows: int
    total_rows: int
    pattern: tuple[RowToken, ...]


@dataclass(frozen=True)
class IdenticalRun:
    """Consecutive rows with the same column set, regardless of the timing gap.

    The tandem detector compares full row tokens ``(gap, columns)``, so a chord repeated with a
    changing rhythm evades it. A run of 8+ identical chords is already a stutter; this catches it.
    """

    start: int
    end: int
    length: int
    columns: tuple[int, ...]


def identical_runs(rows: Sequence[RowToken], min_len: int = 8) -> list[IdenticalRun]:
    """Maximal runs of equal column sets, ignoring the gap token."""
    if min_len < 2:
        raise ValueError("min_len must be >= 2")
    runs: list[IdenticalRun] = []
    if not rows:
        return runs
    start = 0
    for index in range(1, len(rows)):
        if rows[index][1] != rows[index - 1][1]:
            if index - start >= min_len:
                runs.append(IdenticalRun(start, index, index - start, rows[start][1]))
            start = index
    if len(rows) - start >= min_len:
        runs.append(IdenticalRun(
            start, len(rows), len(rows) - start, rows[start][1]))
    return runs


def _row_tokens(times_and_columns: Sequence[tuple[float, set[int]]]) -> list[RowToken]:
    tokens: list[RowToken] = []
    previous: float | None = None
    for slot, columns in times_and_columns:
        gap = 0 if previous is None else int(round(slot - previous))
        previous = slot
        tokens.append((gap, tuple(sorted(columns))))
    return tokens


def chart_row_tokens(path: str | Path) -> list[RowToken]:
    """Row tokens for an .osu chart, using absolute 1/48-beat slots for the gap."""
    beatmap = load(path)
    schedule = TimingSchedule.from_beatmap(beatmap)
    rows: dict[float, set[int]] = {}
    for obj in beatmap.hit_objects:
        slot = round(schedule.beat_at(obj.time) * R, 3)
        rows.setdefault(slot, set()).add(beatmap.column_of(obj))
    return _row_tokens([(slot, rows[slot]) for slot in sorted(rows)])


def token_row_tokens(
    head_ids: Iterable[int],
    state_ids: Iterable[Sequence[int]],
    bar_slots: Sequence[int] | None = None,
    meter: int = 4,
) -> tuple[list[RowToken], list[int]]:
    """Row tokens and their content-bar index from a token stream.

    ``bar_slots`` is the per-content-bar slot count from the example; without it the nominal
    ``R * meter`` grid is used.  BAR tokens advance the bar; POS tokens become row tokens.
    """
    heads = list(head_ids)
    states = list(state_ids)
    if len(heads) != len(states):
        raise ValueError("heads and states must have the same length")
    prefix = [0]
    if bar_slots:
        for span in bar_slots:
            prefix.append(prefix[-1] + int(span))
    rows: list[RowToken] = []
    bars: list[int] = []
    previous: int | None = None
    bar = -1
    for head, state in zip(heads, states):
        if int(head) == HEAD_BAR:
            bar += 1
            continue
        pos = int(head) - HEAD_POS_BASE
        if pos < 0:
            raise ValueError("invalid POS token: {}".format(head))
        if bar < 0:
            slot = pos
        elif bar_slots:
            base = prefix[min(bar, len(prefix) - 1)]
            width = (prefix[bar + 1] - prefix[bar]) if bar + 1 < len(prefix) else R * meter
            slot = base + min(pos, max(width - 1, 0))
        else:
            slot = bar * R * meter + pos
        gap = 0 if previous is None else slot - previous
        previous = slot
        columns = [column for column, value in enumerate(state) if int(value) != NONE]
        if not columns:
            continue
        rows.append((int(gap), tuple(columns)))
        bars.append(max(bar, 0))
    return rows, bars


def ngram_stats(
    rows: Sequence[RowToken],
    k: int = 16,
    *,
    min_count: int = 2,
) -> RepeatStats | None:
    """Most frequent k-row pattern and its union coverage."""
    if k < 1:
        raise ValueError("k must be >= 1")
    if len(rows) < k:
        return None
    counts = Counter(tuple(rows[index:index + k]) for index in range(len(rows) - k + 1))
    pattern, count = counts.most_common(1)[0]
    starts = tuple(
        index for index in range(len(rows) - k + 1)
        if tuple(rows[index:index + k]) == pattern
    )
    covered = set()
    for start in starts:
        covered.update(range(start, start + k))
    coverage = len(covered) / len(rows)
    return RepeatStats(
        k=k,
        pattern=pattern,
        count=count,
        covered_rows=len(covered),
        total_rows=len(rows),
        coverage=coverage,
        repeat_coverage=coverage if count >= min_count else 0.0,
        span=starts[-1] + k - starts[0],
        starts=starts,
    )


def tandem_repeats(
    rows: Sequence[RowToken],
    *,
    max_period: int = 32,
    min_span: int = 16,
    min_repeats: float = 3.0,
) -> list[TandemRepeat]:
    """All maximal periodic runs with at least ``min_repeats`` repetitions.

    For each candidate period ``p`` the scan finds maximal runs where ``rows[i] == rows[i+p]``.
    A run of ``L`` matching positions covers ``L + p`` rows and has ``(L + p) / p`` periods.
    Results are deduplicated by ``(start, span)``, keeping the smallest period, and ranked by
    coverage then repeats.  This has no fixed k, so a 6-row loop repeated 20 times is found even
    though 16 is not a multiple of 6.
    """
    if max_period < 1:
        raise ValueError("max_period must be >= 1")
    if min_span < 2:
        raise ValueError("min_span must be >= 2")
    if min_repeats < 1.0:
        raise ValueError("min_repeats must be >= 1")
    n = len(rows)
    if n < min_span:
        return []
    found: dict[tuple[int, int], TandemRepeat] = {}
    for period in range(1, min(max_period, n - 1) + 1):
        index = 0
        while index + period < n:
            if rows[index] != rows[index + period]:
                index += 1
                continue
            start = index
            while index + period < n and rows[index] == rows[index + period]:
                index += 1
            length = index - start
            span = length + period
            if span < min_span:
                continue
            repeats = span / period
            if repeats + 1e-9 < min_repeats:
                continue
            key = (start, span)
            previous = found.get(key)
            if previous is not None and previous.period <= period:
                continue
            found[key] = TandemRepeat(
                period=period,
                span=span,
                repeats=repeats,
                coverage=span / n,
                start=start,
                end=start + span,
                covered_rows=span,
                total_rows=n,
                pattern=tuple(rows[start:start + period]),
            )
    return sorted(
        found.values(),
        key=lambda repeat: (-repeat.coverage, -repeat.repeats, repeat.period),
    )


def is_loop_repeat(repeat: TandemRepeat | None) -> bool:
    """Tiered loop rule: short motifs are loops at fewer repeats than long sections.

    A 2-row trill repeated 10 times is a stutter; a 32-row chorus repeated 4 times is structure.
    Thresholds are deliberately below the human p99 for short periods and above it for long ones.
    """
    if repeat is None:
        return False
    period, repeats, span = repeat.period, repeat.repeats, repeat.span
    if period <= 4:
        return repeats >= 10 and span >= 32
    if period <= 8:
        return repeats >= 8 and span >= 48
    if period <= 16:
        return repeats >= 5 and span >= 64
    return repeats >= 5 and span >= 128


def loop_repeats(
    rows: Sequence[RowToken],
    *,
    max_period: int = 32,
    min_span: int = 16,
    min_repeats: float = 3.0,
) -> list[TandemRepeat]:
    """Tandem repeats that pass the tiered loop rule, most severe first."""
    return [
        repeat for repeat in tandem_repeats(
            rows,
            max_period=max_period,
            min_span=min_span,
            min_repeats=min_repeats,
        )
        if is_loop_repeat(repeat)
    ]


def loop_cut_rows(
    rows: Sequence[RowToken],
    *,
    min_identical: int = 8,
    max_period: int = 32,
    min_span: int = 16,
    min_repeats: float = 3.0,
    row_slots: Sequence[int] | None = None,
    human_rows: Sequence[tuple[int, tuple[int, ...]]] | None = None,
) -> dict[str, list[int]]:
    """Row indices for before/entry/inside/after loop cuts.

    ``before`` is a clean prefix (learn not to enter), ``entry`` ends after the first row of an
    identical run when the human leaves immediately, and ``inside`` ends partway through the run.
    ``after`` contains the whole run (recovery; not used for contrast).

    When ``human_rows`` and ``row_slots`` are supplied, identical runs are cut around the
    **human break** instead of a fixed 2-6-repeat count.  A single break-aligned cut is not enough:
    cuts approaching the break (learn to leave on time) and shortly after it (recover from having
    looped too long) are all wrong cases.  If the human never leaves the run, there is no
    inside/entry correction to learn -- a music-aligned human repeat is not a failure.
    """
    before: set[int] = set()
    entry: set[int] = set()
    inside: set[int] = set()
    after: set[int] = set()
    human_slots = [slot for slot, _ in human_rows] if human_rows else []
    for run in identical_runs(rows, min_len=min_identical):
        if run.start > 0:
            before.add(run.start - 1)
        if human_rows and row_slots and human_slots:
            break_index = None
            for index in range(run.start, run.end):
                position = bisect_right(human_slots, row_slots[index])
                if position >= len(human_rows):
                    break
                if human_rows[position][1] != run.columns:
                    break_index = index
                    break
            if break_index is not None:
                if break_index == run.start:
                    entry.add(run.start)
                # Cut at the break, shortly before it (approach), and shortly after it
                # (recovery after looping past the human break).  The negative continuation still
                # contains the rest of the run, so every one is a wrong case.
                for offset in (-6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6):
                    index = break_index + offset
                    if run.start <= index < run.end and index not in entry:
                        inside.add(index)
        else:
            for repeated in range(2, min(6, run.length - 1) + 1):
                inside.add(run.start + repeated - 1)
        after.add(run.end - 1)
    for repeat in loop_repeats(
        rows, max_period=max_period, min_span=min_span, min_repeats=min_repeats
    ):
        if repeat.start > 0:
            before.add(repeat.start - 1)
        step = max(1, repeat.period)
        for extra in range(0, min(4, repeat.end - repeat.start - step)):
            inside.add(repeat.start + step + extra)
        after.add(repeat.end - 1)
    return {
        "before": sorted(before),
        "entry": sorted(entry),
        "inside": sorted(inside),
        "after": sorted(after),
    }


def tandem_repeat_stats(
    rows: Sequence[RowToken],
    *,
    max_period: int = 32,
    min_span: int = 16,
    min_repeats: float = 3.0,
) -> TandemRepeat | None:
    """The most covered periodic run, or ``None``."""
    repeats = tandem_repeats(
        rows, max_period=max_period, min_span=min_span, min_repeats=min_repeats)
    return repeats[0] if repeats else None


def chart_tandem_stats(
    path: str | Path,
    *,
    max_period: int = 32,
    min_span: int = 16,
    min_repeats: float = 3.0,
) -> TandemRepeat | None:
    return tandem_repeat_stats(
        chart_row_tokens(path),
        max_period=max_period,
        min_span=min_span,
        min_repeats=min_repeats,
    )


def chart_loop_repeats(
    path: str | Path,
    *,
    max_period: int = 32,
    min_span: int = 16,
    min_repeats: float = 3.0,
) -> list[TandemRepeat]:
    return loop_repeats(
        chart_row_tokens(path),
        max_period=max_period,
        min_span=min_span,
        min_repeats=min_repeats,
    )


def chart_identical_runs(path: str | Path, min_len: int = 8) -> list[IdenticalRun]:
    return identical_runs(chart_row_tokens(path), min_len=min_len)


def chart_repeat_stats(path: str | Path, k: int = 16, min_count: int = 2) -> RepeatStats | None:
    return ngram_stats(chart_row_tokens(path), k, min_count=min_count)


def token_repeat_stats(
    head_ids: Iterable[int],
    state_ids: Iterable[Sequence[int]],
    bar_slots: Sequence[int] | None = None,
    meter: int = 4,
    k: int = 16,
    min_count: int = 2,
) -> RepeatStats | None:
    rows, _ = token_row_tokens(head_ids, state_ids, bar_slots, meter)
    return ngram_stats(rows, k, min_count=min_count)


def loop_cuts(
    head_ids: Iterable[int],
    state_ids: Iterable[Sequence[int]],
    n_bars: int,
    bar_slots: Sequence[int] | None = None,
    meter: int = 4,
    *,
    max_period: int = 32,
    min_span: int = 16,
    min_repeats: float = 3.0,
    min_coverage: float = 0.0,
    min_identical: int = 8,
) -> list[int]:
    """BAR-token cut indices whose human continuation starts inside a detected loop.

    ``self_pair`` treats cut c as "keep generated bars 0..c-1, then use the human rows from
    content bar c".  A loop covering content bar b therefore contributes cut b; cut 0 is illegal
    because it would have no generated prefix.  The tandem scan finds any period, not only
    periods that divide a fixed k.
    """
    rows, bars = token_row_tokens(head_ids, state_ids, bar_slots, meter)
    repeats = loop_repeats(
        rows,
        max_period=max_period,
        min_span=min_span,
        min_repeats=min_repeats,
    )
    covered: set[int] = set()
    for repeat in repeats:
        if repeat.coverage < min_coverage:
            continue
        covered.update(range(repeat.start, repeat.end))
    if min_identical:
        for run in identical_runs(rows, min_len=min_identical):
            covered.update(range(run.start, run.end))
    cuts = sorted({
        bars[index]
        for index in covered
        if 0 <= index < len(bars) and 0 < bars[index] < n_bars
    })
    return cuts


def random_cuts(n_bars: int, count: int, rng) -> list[int]:
    """Deterministic sample of legal BAR-token cuts."""
    choices = list(range(1, max(n_bars, 1)))
    if not choices:
        return []
    if count >= len(choices):
        return choices
    return sorted(rng.sample(choices, count))
