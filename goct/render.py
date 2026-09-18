"""Decode GOCT chart tokens into osu!mania hit objects and write a `.osu` file.

GOCT emits a flat token stream per two-beat window: `(time token, chart token)` pairs
for that window's **latter** two beats, terminated by the bar token (177).

Two details matter and are handled explicitly here:

1. **Column order.** GOCT's own notebook decodes the chart token with a helper that
   reverses the base-3 digit order, which does not invert its encoder. We index the
   same combination table the encoder uses (`OneThirtyVocabulary.chart_token`), so
   columns round-trip exactly.
2. **Holds.** The encoder maps a hold-end to the same value as a tap
   (`encoded_notes.replace('3', '1')`): state `2` opens a hold and the next non-zero
   event on that column closes it. This mirrors GOCT's `chart_to_notes` pairing, and is
   the only genuinely ambiguous part of the format.
"""
from __future__ import annotations

from pathlib import Path

from vc4k.osu import load, set_format_version
from vc4k.osu_writer import (
    COLUMNS,
    Note,
    notes_to_hitobject_lines,
    replace_hitobjects,
    strip_online_ids,
)
from vc4k.timing import TimingSchedule

BAR_TOKEN = 177
BEAT_TOKEN = 96
CHART_TOKEN_BASE = 97          # chart tokens are 97..176
TWO_BEAT_START_BEAT = 2.0      # the first generated window covers beats 2..4
SLOTS_PER_BEAT = 48


def _combinations() -> list[str]:
    """The 80 non-empty key combinations, in GOCT's encoder order."""
    out = []
    for a in range(3):
        for b in range(3):
            for c in range(3):
                for d in range(3):
                    if a + b + c + d == 0:
                        continue
                    out.append(f"{a}{b}{c}{d}")
    return out


COMBINATIONS = _combinations()


def decode_chart_token(token: int) -> tuple[int, int, int, int]:
    """Return the per-column states (0/1/2) for a chart token in 97..176."""
    if not CHART_TOKEN_BASE <= token <= CHART_TOKEN_BASE + len(COMBINATIONS) - 1:
        raise ValueError(f"not a chart token: {token}")
    return tuple(int(ch) for ch in COMBINATIONS[token - CHART_TOKEN_BASE])  # type: ignore[return-value]


def tokens_to_notes(windows, first_target_beat: float = TWO_BEAT_START_BEAT) -> list[Note]:
    """Decode generated windows (iterable of token sequences) into notes.

    Each window holds the tokens for its latter two beats, matching what
    `goct.infer.generate_greedy` produces. Beats are musical beats relative to the
    first timing point, exactly as GOCT numbers them.
    """
    notes: list[Note] = []
    open_holds = [-1] * COLUMNS
    beat_phase = 0

    for window_index, tokens in enumerate(windows):
        base_beat = first_target_beat + 2 * window_index
        for raw in tokens:
            token = int(raw)
            if token < BEAT_TOKEN:
                beat_phase = token
            elif token == BAR_TOKEN:
                break
            elif token >= CHART_TOKEN_BASE:
                beat = base_beat + beat_phase / SLOTS_PER_BEAT
                for column, state in enumerate(decode_chart_token(token)):
                    if state == 0:
                        continue
                    if open_holds[column] >= 0:
                        notes[open_holds[column]].end_beat = beat
                        notes[open_holds[column]].is_hold = True
                        open_holds[column] = -1
                        continue
                    if state == 2:
                        open_holds[column] = len(notes)
                    notes.append(Note(beat=beat, column=column))
    return notes


def render_osu(
    source_osu: str | Path,
    windows,
    out_path: str | Path,
    format_version: int | None = None,
) -> list[Note]:
    """Write a playable `.osu` from generated token windows.

    All non-`[HitObjects]` sections (General, Metadata, Difficulty, Events,
    TimingPoints) are copied verbatim from `source_osu`, so the output keeps the
    source's format version. Pass `format_version` to force one instead — osu!(stable)
    expects `14`, osu!(lazer) writes `128`.
    """
    source_path = Path(source_osu)
    schedule = TimingSchedule.from_beatmap(load(source_path))
    notes = tokens_to_notes(windows)
    text = replace_hitobjects(
        source_path.read_text(encoding="utf-8-sig"),
        notes_to_hitobject_lines(notes, schedule),
    )
    text = strip_online_ids(text)
    if format_version is not None:
        text = set_format_version(text, format_version)
    Path(out_path).write_text(text, encoding="utf-8")
    return notes
