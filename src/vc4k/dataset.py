"""Turn a chart + audio into training tensors for the whole-song model.

A training example is one **bar crop**: the mel span for bars [start, start + n_bars) and the
tokenizer rows for the same span. Cropping is a training convenience only — inference runs the
whole song (see ARCHITECTURE.md section 6, "whole song, bounded attention span").

The mel is indexed by global 1/48-beat slot (slot 0 = musical beat 0), matching the tokenizer's
POS grid, so a bar crop is a contiguous slice of mel rows.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .audio import R
from .osu import Beatmap
from .timing import TimingSchedule
from .tokenizer import (
    BAR,
    EOS,
    POS,
    Token,
    encode_tokens,
    first_bar_of,
    to_ids,
)


@dataclass
class Example:
    """One bar crop ready for the model."""

    mel: np.ndarray            # (n_slots, n_mels)
    head_ids: list[int]
    state_ids: list[list[int]]
    difficulty: float
    meter: int
    start_bar: int
    n_bars: int


def tokens_by_bar(tokens, first_bar: int) -> dict[int, list[Token]]:
    """Group a token stream into per-bar chunks. Missing bars are simply absent."""
    by_bar: dict[int, list[Token]] = {}
    bar = first_bar - 1
    current: list[Token] = []
    for token in tokens:
        if token.kind == BAR:
            if current:
                by_bar[bar] = current
            bar += 1
            current = [token]
        elif token.kind == POS:
            current.append(token)
        elif token.kind == EOS:
            break
    if current:
        by_bar[bar] = current
    return by_bar


def crop_tokens(by_bar: dict[int, list[Token]], start_bar: int, n_bars: int) -> list[Token]:
    """The token stream for bars [start_bar, start_bar + n_bars), ending in EOS."""
    out: list[Token] = []
    for bar in range(start_bar, start_bar + n_bars):
        out.extend(by_bar.get(bar, [Token(BAR)]))
    out.append(Token(EOS))
    return out


def crop_mel(mel: np.ndarray, schedule: TimingSchedule, start_bar: int, n_bars: int) -> np.ndarray:
    """Contiguous mel rows for bars [start_bar, start_bar + n_bars).

    Bars before the first timing point have negative slot indices; those rows are zero-padded so
    the crop always starts at the requested bar.
    """
    slot0 = round(schedule.bar_start_beat(start_bar) * R)
    slot1 = round(schedule.bar_start_beat(start_bar + n_bars) * R)
    n_mels = mel.shape[1]
    if slot0 < 0:
        head = np.zeros((-slot0, n_mels), dtype=mel.dtype)
        return np.concatenate([head, mel[: max(slot1, 0)]], axis=0)
    return mel[slot0:slot1]


def examples_for_chart(
    beatmap: Beatmap,
    schedule: TimingSchedule,
    mel: np.ndarray,
    *,
    n_bars: int,
    difficulty: float = 0.0,
    stride: int | None = None,
) -> list[Example]:
    """Crop a chart's mel + tokens into fixed-length bar examples."""
    first = first_bar_of(beatmap, schedule)
    by_bar = tokens_by_bar(encode_tokens(beatmap, schedule), first)
    last = max(by_bar) if by_bar else first
    stride = stride or n_bars
    examples: list[Example] = []
    for start in range(first, last + 1, stride):
        tokens = crop_tokens(by_bar, start, n_bars)
        heads, states = to_ids(tokens)
        examples.append(
            Example(
                mel=crop_mel(mel, schedule, start, n_bars),
                head_ids=heads,
                state_ids=states,
                difficulty=difficulty,
                meter=schedule.meter_of_bar(start),
                start_bar=start,
                n_bars=n_bars,
            )
        )
    return examples
