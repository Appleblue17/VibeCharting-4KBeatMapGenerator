"""Pattern-level repetition metrics for charts and generated token streams.

A row token is ``(gap, columns)``: the gap from the previous row on the 1/48-beat grid and the
sorted active columns.  The gap makes the metric rhythm-aware; columns alone would call two
different rhythms with the same chord order identical.

The top-k n-gram is the most frequent exact sequence of k row tokens.  ``count`` is the number of
window starts, ``coverage`` is the union of the rows those windows cover divided by the chart's row
count.  A single occurrence covers k rows but is not a repetition, so callers that rank severity
should gate on ``count >= min_count`` and use ``repeat_coverage``.
"""
from __future__ import annotations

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
    k: int = 16,
    min_count: int = 2,
) -> list[int]:
    """BAR-token cut indices whose human continuation starts inside a detected loop.

    ``self_pair`` treats cut c as "keep generated bars 0..c-1, then use the human rows from
    content bar c".  A loop covering content bar b therefore contributes cut b; cut 0 is illegal
    because it would have no generated prefix.
    """
    rows, bars = token_row_tokens(head_ids, state_ids, bar_slots, meter)
    stats = ngram_stats(rows, k, min_count=min_count)
    if stats is None or stats.count < min_count:
        return []
    covered = set()
    for start in stats.starts:
        covered.update(range(start, start + k))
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
