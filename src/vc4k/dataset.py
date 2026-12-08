"""Turn a chart + audio into training tensors for the whole-song model.

A training example is one **bar crop**: the mel span for bars [start, start + n_bars) and the
tokenizer rows for the same span. Cropping is a training convenience only — inference runs the
whole song (see ARCHITECTURE.md section 6, "whole song, bounded attention span").

The mel is indexed by global 1/48-beat slot (slot 0 = musical beat 0), matching the tokenizer's
POS grid, so a bar crop is a contiguous slice of mel rows.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .audio import R
from .osu import Beatmap
from .timing import TimingSchedule
from .tokenizer import (
    BAR,
    HOLD_BODY,
    HOLD_HEAD,
    HOLD_TAIL,
    NONE,
    POS,
    TAP,
    Token,
    encode_tokens,
    first_bar_of,
    to_ids,
)

# A crop must span at least one beat of audio; shorter spans come from pathological timing
# (several uninherited points inside one beat) and cannot be aligned to the grid.
MIN_CROP_BEATS = 1.0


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
    bar_slots: list[int] | None = None  # mel slots actually spanned by each bar (see bar_slot_spans)
    bar_activity: list[int] | None = None  # non-none key states per content bar (aux density target)
    bar_onset_prior: list | None = None  # per-bar onset distribution over slots (output-side prior)
    plan_profile: list[list[float]] | None = None  # per-window (rows/bar, cells/row, hold frac), normalised
    msd: list[float] | None = None  # optional chart-level Etterna MSD target for the aux head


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
    if current:
        by_bar[bar] = current
    return by_bar


def crop_tokens(by_bar: dict[int, list[Token]], start_bar: int, n_bars: int) -> list[Token]:
    """Token stream for bars [start_bar, start_bar + n_bars), plus a closing BAR.

    The closing BAR is the terminator now that there is no EOS: it teaches the model to end the
    last bar, and fixed-length decoding stops once it is emitted.
    """
    out: list[Token] = []
    for bar in range(start_bar, start_bar + n_bars):
        out.extend(by_bar.get(bar, [Token(BAR)]))
    out.append(Token(BAR))
    return out


def crop_mel(mel: np.ndarray, schedule: TimingSchedule, start_bar: int, n_bars: int) -> np.ndarray:
    """Contiguous mel rows for bars [start_bar, start_bar + n_bars), length slot1 - slot0.

    Bars before the first timing point have negative slot indices and bars past the end of the
    audio run out of mel rows; both are zero-padded, so every crop has the length its token
    stream implies (the conv stem cannot consume an empty span).
    """
    slot0 = round(schedule.bar_start_beat(start_bar) * R)
    slot1 = round(schedule.bar_start_beat(start_bar + n_bars) * R)
    n_mels = mel.shape[1]
    length = max(slot1 - slot0, 0)
    if slot0 < 0:
        head = np.zeros((-slot0, n_mels), dtype=mel.dtype)
        crop = np.concatenate([head, mel[: max(slot1, 0)]], axis=0)
    else:
        crop = mel[slot0:slot1]
    if len(crop) < length:
        crop = np.concatenate(
            [crop, np.zeros((length - len(crop), n_mels), dtype=mel.dtype)], axis=0
        )
    elif len(crop) > length:
        crop = crop[:length]
    return crop


def bar_slot_spans(schedule: TimingSchedule, first_bar: int, last_bar: int) -> list[int]:
    """Mel slots (`1/48` beat) actually spanned by each bar in `[first_bar, last_bar]`.

    A bar is not always `R * meter_of_bar(bar)` slots long: the tokenizer convention that every
    uninherited timing point starts a new bar truncates the bar before a point that lands mid-bar,
    so `bar_start_beat` (the true span) and `meter_of_bar` (nominal) disagree. These spans use the
    same rounded boundaries as `crop_mel`, so they tile the crop exactly: their sum is the crop
    length, and a decoder position `pos` is legal iff `pos < span`.
    """
    return [
        round(schedule.bar_start_beat(bar + 1) * R) - round(schedule.bar_start_beat(bar) * R)
        for bar in range(first_bar, last_bar + 1)
    ]


def bar_activity_counts(by_bar: dict[int, list[Token]], first_bar: int, n_bars: int) -> list[int]:
    """Non-none key states per content bar: the target for the auxiliary density loss.

    One count per bar in [first_bar, first_bar + n_bars); an empty bar is 0. This is the
    token-level "how much is happening here" signal the encoder is asked to predict, which is
    what makes note density track the audio instead of only the difficulty scalar.
    """
    counts: list[int] = []
    for bar in range(first_bar, first_bar + n_bars):
        total = 0
        for token in by_bar.get(bar, []):
            if token.kind == POS:
                total += sum(1 for state in token.states if state != NONE)
        counts.append(total)
    return counts


PLAN_ROWS_SCALE = 3.0   # log1p(rows/bar) divisors: keep the three channels O(1)
PLAN_CELLS_SCALE = 1.0


def window_profile(by_bar: dict[int, list[Token]], first_bar: int, n_bars: int,
                   window: int) -> list[list[float]] | None:
    """Per-window difficulty/texture plan, normalised to O(1) channels.

    One row per ``window`` bars (the last window may be partial):
    ``log1p(rows/bar) / PLAN_ROWS_SCALE``, ``log1p(cells/row) / PLAN_CELLS_SCALE`` and the hold
    fraction (hold cells / non-none cells).  Silent windows are 0/0/0 rather than dropped, so the
    head is also taught where *not* to put notes.  The scales are approximate corpus scales; the
    head learns the inverse mapping and the loss is Huber, so only the loss balance depends on them.
    """
    if window <= 0 or n_bars <= 0:
        return None
    profile: list[list[float]] = []
    for start in range(first_bar, first_bar + n_bars, window):
        end = min(start + window, first_bar + n_bars)
        bars = end - start
        rows = events = hold_events = 0
        for bar in range(start, end):
            for token in by_bar.get(bar, []):
                if token.kind != POS:
                    continue
                rows += 1
                for state in token.states:
                    if state == NONE:
                        continue
                    if state in (TAP, HOLD_HEAD, HOLD_TAIL):
                        events += 1
                    if state in (HOLD_HEAD, HOLD_TAIL):
                        hold_events += 1
        rows_per_bar = rows / bars if bars else 0.0
        # Press + release events (a hold counts once at its head and once at its tail).
        # HOLD_BODY is deliberately excluded: it is a tokenizer placeholder at intermediate bars,
        # not a press or release.
        per_row = (events / rows) if rows else 0.0
        hold_fraction = hold_events / events if events else 0.0
        profile.append([
            math.log1p(rows_per_bar) / PLAN_ROWS_SCALE,
            math.log1p(per_row) / PLAN_CELLS_SCALE,
            hold_fraction,
        ])
    return profile


def onset_prior_for_bars(mel: np.ndarray, bar_slots: list[int]) -> list[np.ndarray]:
    """Per-bar onset-strength distribution over the bar's 1/48 slots (output-side prior).

    Positive log-mel flux (half-wave rectified frame difference, averaged over mel bins) is the
    standard cheap onset detector. Each content bar's flux is normalised to a distribution so it
    can smooth the position-head target toward the music (train.onset_prior_loss). A fully silent
    or very short bar falls back to uniform, which leaves the position distribution unchanged.
    """
    if not bar_slots or len(mel) == 0:
        return []
    strength = np.zeros(len(mel), dtype=np.float64)
    if len(mel) > 1:
        flux = np.maximum(0.0, np.diff(mel.astype(np.float64), axis=0))
        strength[1:] = flux.mean(axis=1)
    priors = []
    offset = 0
    for slots in bar_slots:
        count = max(0, min(int(slots), len(mel) - offset))
        if count == 0:
            priors.append(np.zeros((0,), dtype=np.float32))
            continue
        patch = strength[offset : offset + count]
        total = float(patch.sum())
        patch = patch / total if total > 0 else np.full(count, 1.0 / count)
        priors.append(patch.astype(np.float32))
        offset += count
    return priors


def examples_for_chart(
    beatmap: Beatmap,
    schedule: TimingSchedule,
    mel: np.ndarray,
    *,
    n_bars: int,
    difficulty: float = 0.0,
    stride: int | None = None,
    plan_window_bars: int = 0,
) -> list[Example]:
    """Crop a chart's mel + tokens into fixed-length bar examples."""
    first = first_bar_of(beatmap, schedule)
    by_bar = tokens_by_bar(encode_tokens(beatmap, schedule), first)
    last = max(by_bar) if by_bar else first
    stride = stride or n_bars
    examples: list[Example] = []
    for start in range(first, last + 1, stride):
        span = schedule.bar_start_beat(start + n_bars) - schedule.bar_start_beat(start)
        if span < MIN_CROP_BEATS:
            continue
        tokens = crop_tokens(by_bar, start, n_bars)
        heads, states = to_ids(tokens)
        crop = crop_mel(mel, schedule, start, n_bars)
        spans = bar_slot_spans(schedule, start, start + n_bars - 1)
        examples.append(
            Example(
                mel=crop,
                head_ids=heads,
                state_ids=states,
                difficulty=difficulty,
                meter=schedule.meter_of_bar(start),
                start_bar=start,
                n_bars=n_bars,
                bar_slots=spans,
                bar_activity=bar_activity_counts(by_bar, start, n_bars),
                bar_onset_prior=onset_prior_for_bars(crop, spans),
                plan_profile=window_profile(by_bar, start, n_bars, plan_window_bars),
            )
        )
    return examples


def whole_song_example(
    beatmap: Beatmap,
    schedule: TimingSchedule,
    mel: np.ndarray,
    *,
    difficulty: float = 0.0,
    last_bar: int | None = None,
    window: str = "audio",
    plan_window_bars: int = 0,
) -> Example:
    """One example covering the whole song (the design's training sequence).

    Every row then carries its true prefix; this replaces cropping for the real training run.

    The span runs to the **end of the audio**, not to the last bar that holds a note. Inference
    does the same (generate.py), so training on the note span alone left a chart's trailing bars
    - often digital silence after the outro - outside the training distribution and the model
    filled them with notes. Including them teaches the empty-bar and closing-BAR pattern.

    window="notes" restores the old note-span behaviour. It exists only as an ablation control: the two
    spans differ for every chart with a trailing outro, so a comparison across them isolates that change.
    """
    first = first_bar_of(beatmap, schedule)
    by_bar = tokens_by_bar(encode_tokens(beatmap, schedule), first)
    note_last = max(by_bar) if by_bar else first
    audio_last = schedule.bar_and_beat((len(mel) - 1) / R)[0] if len(mel) else note_last
    if last_bar is not None:
        last = last_bar
    elif window == "audio":
        last = max(note_last, audio_last)
    elif window == "notes":
        last = note_last
    else:
        raise ValueError("window must be 'audio' or 'notes'")
    n_bars = last - first + 1
    heads, states = to_ids(crop_tokens(by_bar, first, n_bars))
    crop = crop_mel(mel, schedule, first, n_bars)
    spans = bar_slot_spans(schedule, first, last)
    return Example(
        mel=crop,
        head_ids=heads,
        state_ids=states,
        difficulty=difficulty,
        meter=schedule.meter_of_bar(first),
        start_bar=first,
        n_bars=n_bars,
        bar_slots=spans,
        bar_activity=bar_activity_counts(by_bar, first, n_bars),
        bar_onset_prior=onset_prior_for_bars(crop, spans),
        plan_profile=window_profile(by_bar, first, n_bars, plan_window_bars),
    )
