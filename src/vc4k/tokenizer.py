"""Our chart tokenizer: osu file <-> a bar-relative 1/48-beat token stream.

Schema (authoritative spec: docs/LITERATURE-REVIEW.md section 7):

- one decoder step = one grid row;
- a discrete head emits BAR or POS(p); there is no EOS - decoding is fixed-length, so the chart
  ends after the known bar count (docs/DEVELOPMENT-LOG.md);
- exactly one BAR per bar (no index); bar identity in the text stream is the count of
  BAR tokens, and the BAR hidden state is the model's per-bar global memory anchor;
- a POS row carries four per-key states over {none, tap, hold-head, hold-body,
  hold-tail}. hold-body is emitted at every bar boundary strictly inside a hold; it is
  informational and ignored when decoding.

Positions are 1/48 beat (R = 48). Encoding a note is round(beat * R); for real charts
this is lossless up to osu's integer-millisecond storage (docs/DEVELOPMENT-LOG.md).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .osu import Beatmap, load, set_format_version
from .osu_writer import Note, notes_to_hitobject_lines, replace_hitobjects, strip_online_ids
from .timing import TimingSchedule

R = 48  # grid positions per beat
COLUMNS = 4

# A hold shorter than this is not playable: osu's editor minimum is around 1/8 beat and autoplay
# drops very short LNs, so decode_notes renders such a head/tail pair as a plain tap at the head.
MIN_HOLD_MS = 50.0

# Per-key states.
NONE = 0
TAP = 1
HOLD_HEAD = 2
HOLD_BODY = 3
HOLD_TAIL = 4
STATE_NAMES = ("none", "tap", "hold-head", "hold-body", "hold-tail")

# Precedence when two objects land on the same key and slot. Structural states
# (hold head/tail) outrank a tap, which outranks an informational hold-body.
_STATE_RANK = {NONE: 0, HOLD_BODY: 1, TAP: 2, HOLD_HEAD: 3, HOLD_TAIL: 3}

# Discrete head ids: BAR, then POS(p) at HEAD_POS_BASE + p.
HEAD_BAR = 0
HEAD_POS_BASE = 1

BAR = "bar"
POS = "pos"


@dataclass(frozen=True)
class Token:
    """One decoder step: a bar marker or a position row."""

    kind: str
    pos: int = -1
    states: tuple[int, int, int, int] = (NONE, NONE, NONE, NONE)


def vocab_size(max_pos: int = R * 16) -> int:
    """Size of the discrete head vocabulary for a given maximum position."""
    return HEAD_POS_BASE + max_pos


def bar_pos(schedule: TimingSchedule, time_ms: float) -> tuple[int, int]:
    """Return (bar, pos) on the 1/48 grid for a millisecond time."""
    bar, beat_in_bar = schedule.bar_and_beat(schedule.beat_at(time_ms))
    pos = round(beat_in_bar * R)
    if pos >= schedule.meter_of_bar(bar) * R:
        bar += 1
        pos = 0
    return bar, pos


def first_bar_of(beatmap: Beatmap, schedule: TimingSchedule | None = None) -> int:
    """The stream's first bar: 0, or lower if a note precedes the first timing point."""
    if schedule is None:
        schedule = TimingSchedule.from_beatmap(beatmap)
    bars = [bar_pos(schedule, obj.time)[0] for obj in beatmap.hit_objects]
    return min(min(bars), 0) if bars else 0


def first_audible_bar(
    schedule: TimingSchedule,
    first: int,
    *,
    audio_start_ms: float = 0.0,
    min_audible_beats: float = 0.125,
) -> int:
    """Advance past a leading bar that is almost entirely before the audio.

    ``crop_mel`` zero-pads negative slots. If a chart's first note precedes the first
    timing point by only a few milliseconds, ``first_bar_of`` still returns -1, so generation
    would start inside a silent bar and decode the intro without hearing it. Skip that bar when
    it holds less than ``min_audible_beats`` of real audio; charts with a substantial pre-timing
    section (a real lead-in) keep their negative first bar.
    """
    if min_audible_beats < 0:
        raise ValueError("min_audible_beats must be >= 0")
    while first < 0:
        start_beat = schedule.bar_start_beat(first)
        bar_start = schedule.time_at(start_beat)
        bar_end = schedule.time_at(schedule.bar_start_beat(first + 1))
        audible = max(0.0, bar_end - max(bar_start, audio_start_ms))
        beat_ms = schedule.section_at_beat(start_beat).ms_per_beat
        if audible >= min_audible_beats * beat_ms:
            break
        first += 1
    return first


def count_collisions(beatmap: Beatmap, schedule: TimingSchedule | None = None) -> int:
    """Objects that share a key and 1/48 slot with another object.

    The schema stores one state per key per cell, so such objects cannot all be
    represented. A non-zero count flags a chart for the corpus filter (the tokenizer
    still encodes it, applying the precedence of _STATE_RANK).
    """
    if schedule is None:
        schedule = TimingSchedule.from_beatmap(beatmap)
    seen: set[tuple[int, int, int]] = set()
    collisions = 0
    for obj in beatmap.hit_objects:
        column = beatmap.column_of(obj)
        cells = [bar_pos(schedule, obj.time)]
        if obj.is_hold and obj.end_time is not None and obj.end_time > obj.time:
            cells.append(bar_pos(schedule, obj.end_time))
        for cell in cells:
            key = (cell[0], cell[1], column)
            if key in seen:
                collisions += 1
            seen.add(key)
    return collisions


def encode_tokens(
    beatmap: Beatmap,
    schedule: TimingSchedule | None = None,
    *,
    one_bar_token_per_bar: bool = True,
) -> list[Token]:
    """Encode a mania beatmap into our token stream."""
    if schedule is None:
        schedule = TimingSchedule.from_beatmap(beatmap)

    rows: dict[tuple[int, int], list[int]] = {}

    def place(bar: int, pos: int, column: int, state: int) -> None:
        cell = rows.setdefault((bar, pos), [NONE] * COLUMNS)
        if _STATE_RANK[state] > _STATE_RANK[cell[column]]:
            cell[column] = state

    for obj in beatmap.hit_objects:
        column = beatmap.column_of(obj)
        bar, pos = bar_pos(schedule, obj.time)
        end = obj.end_time
        if obj.is_hold and end is not None and end > obj.time:
            end_bar, end_pos = bar_pos(schedule, end)
            place(bar, pos, column, HOLD_HEAD)
            place(end_bar, end_pos, column, HOLD_TAIL)
            for mid in range(bar + 1, end_bar):
                place(mid, 0, column, HOLD_BODY)
        else:
            place(bar, pos, column, TAP)

    by_bar: dict[int, list[tuple[int, list[int]]]] = {}
    for (bar, pos), states in rows.items():
        by_bar.setdefault(bar, []).append((pos, states))

    first = min(min(by_bar), 0) if by_bar else 0
    tokens: list[Token] = []
    for bar in (range(first, max(by_bar) + 1) if by_bar else ()):
        if not one_bar_token_per_bar and bar not in by_bar:
            continue
        tokens.append(Token(BAR))
        for pos, states in sorted(by_bar.get(bar, [])):
            tokens.append(Token(POS, pos=pos, states=tuple(states)))
    return tokens


def decode_notes(tokens, schedule: TimingSchedule, *, first_bar: int = 0) -> list[Note]:
    """Decode a token stream back to notes (beats relative to the first timing point).

    first_bar is the bar of the stream's first BAR token (see first_bar_of): normally 0,
    but negative for charts whose first note precedes the first timing point.
    """
    notes: list[Note] = []
    open_holds: list[Note | None] = [None] * COLUMNS
    bar = first_bar - 1
    last_beat = 0.0

    for token in tokens:
        if token.kind == BAR:
            bar += 1
            continue
        if token.kind != POS:
            continue
        if bar < first_bar:
            raise ValueError("POS token before any BAR token")
        beat = schedule.bar_start_beat(bar) + token.pos / R
        last_beat = max(last_beat, beat)
        for column, state in enumerate(token.states):
            if state == NONE:
                continue
            if state == TAP:
                # A tap inside an open hold on the same key is not representable: the hold
                # already occupies the column, and osu renders the pair as overlapping notes
                # that autoplay misses. generate() masks this at sampling time; drop it here too
                # so decode_notes can never render an illegal chart.
                if open_holds[column] is not None:
                    continue
                notes.append(Note(beat=beat, column=column))
            elif state == HOLD_HEAD:
                held = open_holds[column]
                if held is not None:
                    _close(held, beat, schedule)
                open_holds[column] = Note(beat=beat, column=column, is_hold=True, end_beat=beat)
                notes.append(open_holds[column])
            elif state == HOLD_TAIL:
                held = open_holds[column]
                if held is not None:
                    _close(held, beat, schedule)
                    open_holds[column] = None
            # HOLD_BODY is informational: the head/tail pair is authoritative.
    for held in open_holds:
        if held is not None:
            _close(held, last_beat, schedule)
    return notes


def _close(note: Note, beat: float, schedule: TimingSchedule | None = None) -> None:
    duration_ms = None
    if schedule is not None:
        duration_ms = schedule.time_at(beat) - schedule.time_at(note.beat)
    if beat > note.beat and (duration_ms is None or duration_ms >= MIN_HOLD_MS):
        note.is_hold = True
        note.end_beat = beat
    else:
        note.is_hold = False
        note.end_beat = note.beat


def to_ids(tokens, *, max_pos: int = R * 16):
    """Return (head_ids, key_states) aligned per step; states are zeros for BAR rows."""
    heads: list[int] = []
    states: list[tuple[int, int, int, int]] = []
    for token in tokens:
        if token.kind == BAR:
            heads.append(HEAD_BAR)
            states.append((NONE,) * COLUMNS)
        else:
            if not 0 <= token.pos < max_pos:
                raise ValueError("POS {} out of range [0, {})".format(token.pos, max_pos))
            heads.append(HEAD_POS_BASE + token.pos)
            states.append(token.states)
    return heads, states


def from_ids(head_ids, state_ids):
    """Rebuild Tokens from model ids (inverse of to_ids)."""
    tokens: list[Token] = []
    for head, state in zip(head_ids, state_ids):
        if head == HEAD_BAR:
            tokens.append(Token(BAR))
        else:
            tokens.append(Token(POS, pos=head - HEAD_POS_BASE, states=tuple(state)))
    return tokens


def render_tokens_to_osu(
    source_osu: str | Path,
    tokens,
    out_path: str | Path,
    *,
    format_version: int | None = None,
    schedule: TimingSchedule | None = None,
) -> list[Note]:
    """Write a playable osu file from our tokens, reusing the source's other sections."""
    source_path = Path(source_osu)
    beatmap = load(source_path)
    if schedule is None:
        schedule = TimingSchedule.from_beatmap(beatmap)
    notes = decode_notes(tokens, schedule, first_bar=first_bar_of(beatmap, schedule))
    text = replace_hitobjects(
        source_path.read_text(encoding="utf-8-sig"),
        notes_to_hitobject_lines(notes, schedule),
    )
    text = strip_online_ids(text)
    if format_version is not None:
        text = set_format_version(text, format_version)
    Path(out_path).write_text(text, encoding="utf-8")
    return notes
