"""Chart-derived window targets for v5."""
from __future__ import annotations

import math
import statistics

from ..tokenizer import HEAD_BAR, HEAD_POS_BASE, HOLD_HEAD, HOLD_TAIL, NONE, R


WINDOW_CHANNELS = 6


def _bar_stats(head_ids, state_ids):
    # The final BAR closes a training chart; it is not a content bar with rows of its own. A
    # generated prefix may end without the closing BAR, so only subtract it when it is present.
    bar_tokens = sum(1 for head in head_ids if head == HEAD_BAR)
    n_bars = bar_tokens - (1 if head_ids and head_ids[-1] == HEAD_BAR else 0)
    n_bars = max(0, n_bars)
    rows = [0] * n_bars
    cells = [0] * n_bars
    holds = [0] * n_bars
    jack = [0] * n_bars
    min_gap = [1.0] * n_bars
    bar = -1
    last_pos: dict[int, int] = {}
    for head, states in zip(head_ids, state_ids):
        if head == HEAD_BAR:
            bar += 1
            last_pos = {}
            continue
        if bar < 0 or bar >= n_bars:
            continue
        pos = int(head) - HEAD_POS_BASE
        rows[bar] += 1
        for column, state in enumerate(states):
            if state == NONE:
                continue
            cells[bar] += 1
            if state in (HOLD_HEAD, HOLD_TAIL):
                holds[bar] += 1
            previous = last_pos.get(column)
            if previous is not None:
                gap = pos - previous
                if gap > 0:
                    if gap <= max(1, R // 4):
                        jack[bar] += 1
                    min_gap[bar] = min(min_gap[bar], gap / R)
            last_pos[column] = pos
    return rows, cells, holds, jack, min_gap


def window_features(head_ids, state_ids, window_bars: int = 8):
    """Per-window targets: rows/bar, cells/row, hold, jack rate, min gap, abrupt max.

    The values are deliberately cheap, chart-only targets rather than Etterna scores. Silent
    windows are kept as zero vectors so the model also learns where not to place notes.
    """
    if window_bars < 1:
        raise ValueError("window_bars must be >= 1")
    rows, cells, holds, jack, min_gap = _bar_stats(head_ids, state_ids)
    n_bars = len(rows)
    if n_bars == 0:
        return []
    features = []
    for start in range(0, n_bars, window_bars):
        end = min(start + window_bars, n_bars)
        bars = end - start
        rows_sum = sum(rows[start:end])
        cells_sum = sum(cells[start:end])
        holds_sum = sum(holds[start:end])
        jack_sum = sum(jack[start:end])
        rows_per_bar = rows_sum / bars
        cells_per_row = cells_sum / rows_sum if rows_sum else 0.0
        hold_fraction = holds_sum / cells_sum if cells_sum else 0.0
        jack_rate = jack_sum / rows_sum if rows_sum else 0.0
        gap = min(min_gap[start:end]) if bars else 1.0
        bar_jack = [jack[i] / rows[i] if rows[i] else 0.0 for i in range(start, end)]
        center = statistics.median(bar_jack) if bar_jack else 0.0
        abrupt = max((value - center for value in bar_jack), default=0.0)
        features.append([
            min(math.log1p(rows_per_bar) / math.log1p(32), 1.0),
            min(math.log1p(cells_per_row) / math.log1p(4), 1.0),
            min(max(hold_fraction, 0.0), 1.0),
            min(max(jack_rate, 0.0), 1.0),
            min(max(gap, 0.0), 1.0),
            min(max(abrupt, 0.0), 1.0),
        ])
    return features
