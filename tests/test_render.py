from vc4k.goct.render import (
    BAR_TOKEN,
    CHART_TOKEN_BASE,
    COMBINATIONS,
    decode_chart_token,
    tokens_to_notes,
)
from vc4k.osu_writer import (
    Note,
    note_to_hitobject,
    notes_to_hitobject_lines,
    replace_hitobjects,
)
from vc4k.osu import parse
from vc4k.timing import TimingSchedule

OSU = """osu file format v14

[General]
AudioFilename: audio.mp3
Mode: 3

[Metadata]
Title:T
Artist:A
Creator:C
Version:V

[Difficulty]
CircleSize:4

[TimingPoints]
0,500,4,2,0,60,1,0

[HitObjects]
"""


def token_for(combo: str) -> int:
    return CHART_TOKEN_BASE + COMBINATIONS.index(combo)


def test_decode_chart_token_matches_encoder_order():
    # token 97 is the first non-empty combination, "0001" -> last column
    assert decode_chart_token(97) == (0, 0, 0, 1)
    assert decode_chart_token(176) == (2, 2, 2, 2)
    for index, combo in enumerate(COMBINATIONS):
        assert decode_chart_token(CHART_TOKEN_BASE + index) == tuple(int(c) for c in combo)


def test_tokens_to_notes_tap_and_hold():
    windows = [[0, token_for("1000"), 24, token_for("0200"), 48, token_for("0100")]]
    notes = tokens_to_notes(windows)
    assert notes[0] == Note(beat=2.0, column=0)
    assert notes[1].column == 1
    assert notes[1].beat == 2.5
    assert notes[1].is_hold is True
    assert notes[1].end_beat == 3.0
    assert len(notes) == 2


def test_bar_token_ends_a_window():
    windows = [[0, token_for("1000"), BAR_TOKEN, 24, token_for("0100")]]
    notes = tokens_to_notes(windows)
    assert len(notes) == 1
    assert notes[0].column == 0


def test_second_window_offset():
    windows = [[0, token_for("0001")], [0, token_for("1000")]]
    notes = tokens_to_notes(windows)
    assert [n.beat for n in notes] == [2.0, 4.0]


def test_note_to_hitobject_formatting():
    schedule = TimingSchedule.from_beatmap(parse(OSU))
    tap = note_to_hitobject(Note(beat=0.0, column=0), schedule)
    hold = note_to_hitobject(Note(beat=1.0, column=3, is_hold=True, end_beat=2.0), schedule)
    assert tap == "64,192,0,1,0,0:0:0:0:"
    assert hold == "448,192,500,128,0,1000:0:0:0:0:"


def test_notes_to_hitobject_lines_sorted():
    schedule = TimingSchedule.from_beatmap(parse(OSU))
    notes = [Note(beat=1.0, column=2), Note(beat=0.0, column=3), Note(beat=0.0, column=0)]
    lines = notes_to_hitobject_lines(notes, schedule)
    assert lines[0] == "64,192,0,1,0,0:0:0:0:"      # beat 0, column 0
    assert lines[1] == "448,192,0,1,0,0:0:0:0:"      # beat 0, column 3
    assert lines[2] == "320,192,500,1,0,0:0:0:0:"    # beat 1, column 2


def test_replace_hitobjects_preserves_other_sections():
    out = replace_hitobjects(OSU, ["64,192,0,1,0,0:0:0:0:"])
    assert "[TimingPoints]" in out
    assert "0,500,4,2,0,60,1,0" in out
    assert out.strip().endswith("64,192,0,1,0,0:0:0:0:")
    assert out.count("[HitObjects]") == 1


def test_render_osu_roundtrip(tmp_path):
    from vc4k.goct.render import render_osu

    source = tmp_path / "src.osu"
    source.write_text(OSU, encoding="utf-8")
    windows = [[0, token_for("1000"), 24, token_for("0001")]]

    out = tmp_path / "out.osu"
    notes = render_osu(source, windows, out)

    assert len(notes) == 2
    rendered = parse(out.read_text(encoding="utf-8"))
    assert len(rendered.hit_objects) == 2
    assert [rendered.column_of(o) for o in rendered.hit_objects] == [0, 3]
    assert rendered.timing_points[0].beat_length == 500
    assert rendered.keycount == 4


def test_render_osu_forces_format_version(tmp_path):
    from vc4k.goct.render import render_osu

    source = tmp_path / "src.osu"
    source.write_text(OSU, encoding="utf-8")
    out = tmp_path / "out.osu"

    render_osu(source, [[0, token_for("1000")]], out, format_version=128)

    assert out.read_text(encoding="utf-8").splitlines()[0] == "osu file format v128"


def test_replace_hitobjects_appends_when_missing():
    out = replace_hitobjects("[General]\nMode: 3\n", ["64,192,0,1,0,0:0:0:0:"])
    assert "[HitObjects]" in out
    assert out.strip().endswith("64,192,0,1,0,0:0:0:0:")
