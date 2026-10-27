import pytest

from vc4k.osu import parse
from vc4k.timing import TimingSchedule
from vc4k.tokenizer import (
    BAR,
    HEAD_BAR,
    HEAD_POS_BASE,
    HOLD_BODY,
    HOLD_HEAD,
    HOLD_TAIL,
    NONE,
    POS,
    R,
    TAP,
    Token,
    count_collisions,
    decode_notes,
    encode_tokens,
    first_audible_bar,
    first_bar_of,
    from_ids,
    render_tokens_to_osu,
    to_ids,
    vocab_size,
)

OSU_4_4 = """osu file format v14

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

OSU_3_4 = OSU_4_4.replace("0,500,4,2,0,60,1,0", "0,500,3,2,0,60,1,0")


def schedule_of(text):
    return TimingSchedule.from_beatmap(parse(text))


def kinds(tokens):
    return [t.kind for t in tokens]


def rows(tokens):
    return [t for t in tokens if t.kind == POS]


def states(tokens):
    return [t.states for t in rows(tokens)]


def test_one_bar_token_per_bar():
    text = OSU_4_4 + "64,192,0,1,0,0:0:0:0:\n192,192,2000,1,0,0:0:0:0:\n"
    tokens = encode_tokens(parse(text))
    assert kinds(tokens) == [BAR, POS, BAR, POS]
    assert [t.pos for t in rows(tokens)] == [0, 0]


def test_chord_is_one_row():
    text = OSU_4_4 + "64,192,0,1,0,0:0:0:0:\n448,192,0,1,0,0:0:0:0:\n"
    tokens = encode_tokens(parse(text))
    assert kinds(tokens) == [BAR, POS]
    assert rows(tokens)[0].states == (TAP, NONE, NONE, TAP)


def test_hold_body_at_bar_boundaries():
    text = OSU_4_4 + "64,192,0,128,0,8000:0:0:0:0:\n"
    tokens = encode_tokens(parse(text))
    assert states(tokens) == [
        (HOLD_HEAD, NONE, NONE, NONE),
        (HOLD_BODY, NONE, NONE, NONE),
        (HOLD_BODY, NONE, NONE, NONE),
        (HOLD_BODY, NONE, NONE, NONE),
        (HOLD_TAIL, NONE, NONE, NONE),
    ]


def test_hold_ending_on_bar_boundary_has_no_body():
    text = OSU_4_4 + "64,192,0,128,0,2000:0:0:0:0:\n"
    tokens = encode_tokens(parse(text))
    assert states(tokens) == [(HOLD_HEAD, NONE, NONE, NONE), (HOLD_TAIL, NONE, NONE, NONE)]


def test_grid_positions_at_48_per_beat():
    text = OSU_4_4 + (
        "64,192,63,1,0,0:0:0:0:\n"
        "192,192,166,1,0,0:0:0:0:\n"
        "320,192,250,1,0,0:0:0:0:\n"
    )
    tokens = encode_tokens(parse(text))
    assert [t.pos for t in rows(tokens)] == [6, 16, 24]


def test_meter_three_four():
    text = OSU_3_4 + "64,192,1500,1,0,0:0:0:0:\n"
    tokens = encode_tokens(parse(text))
    assert kinds(tokens) == [BAR, BAR, POS]
    assert rows(tokens)[0].pos == 0


def test_encode_empty_chart_has_no_tokens():
    assert kinds(encode_tokens(parse(OSU_4_4))) == []


def test_roundtrip_taps():
    text = OSU_4_4 + "\n".join([
        "64,192,0,1,0,0:0:0:0:",
        "192,192,250,1,0,0:0:0:0:",
        "320,192,1000,1,0,0:0:0:0:",
        "448,192,2000,1,0,0:0:0:0:",
    ]) + "\n"
    schedule = schedule_of(text)
    notes = decode_notes(encode_tokens(parse(text), schedule), schedule)
    assert [(n.beat, n.column, n.is_hold) for n in notes] == [
        (0.0, 0, False),
        (0.5, 1, False),
        (2.0, 2, False),
        (4.0, 3, False),
    ]


def test_roundtrip_hold():
    text = OSU_4_4 + "64,192,0,128,0,2000:0:0:0:0:\n"
    schedule = schedule_of(text)
    notes = decode_notes(encode_tokens(parse(text), schedule), schedule)
    assert len(notes) == 1
    assert notes[0].is_hold is True
    assert notes[0].end_beat == 4.0


def test_decode_ignores_orphan_body():
    tokens = [Token(BAR), Token(POS, pos=0, states=(HOLD_BODY, NONE, NONE, NONE))]
    assert decode_notes(tokens, schedule_of(OSU_4_4)) == []


def test_decode_repairs_head_without_tail():
    tokens = [
        Token(BAR),
        Token(POS, pos=0, states=(HOLD_HEAD, NONE, NONE, NONE)),
        Token(POS, pos=48, states=(NONE, TAP, NONE, NONE)),
    ]
    notes = decode_notes(tokens, schedule_of(OSU_4_4))
    held = [n for n in notes if n.column == 0][0]
    assert held.is_hold is True
    assert held.end_beat == 1.0


def test_decode_drops_a_tap_inside_an_open_hold():
    # [head, tap on the same key, tail] is not a legal chart: osu renders it as overlapping
    # notes that autoplay misses. generate() masks it; decode_notes must never emit it either.
    tokens = [
        Token(BAR),
        Token(POS, pos=0, states=(HOLD_HEAD, NONE, NONE, NONE)),
        Token(POS, pos=48, states=(TAP, NONE, NONE, NONE)),
        Token(POS, pos=96, states=(HOLD_TAIL, NONE, NONE, NONE)),
    ]
    notes = decode_notes(tokens, schedule_of(OSU_4_4))
    assert len(notes) == 1
    assert notes[0].is_hold is True
    assert notes[0].end_beat == 2.0


def test_decode_demotes_a_microscopic_hold_to_a_tap():
    # 1/48 beat is ~10 ms here, far below osu's practical minimum; rendering it as a hold would
    # be unplayable and autoplay drops it, so decode_notes demotes it to a tap at the head.
    tokens = [
        Token(BAR),
        Token(POS, pos=0, states=(HOLD_HEAD, NONE, NONE, NONE)),
        Token(POS, pos=1, states=(HOLD_TAIL, NONE, NONE, NONE)),
    ]
    notes = decode_notes(tokens, schedule_of(OSU_4_4))
    assert len(notes) == 1
    assert notes[0].is_hold is False


def test_to_ids_vocab_and_alignment():
    text = OSU_4_4 + "64,192,0,1,0,0:0:0:0:\n"
    tokens = encode_tokens(parse(text))
    heads, key_states = to_ids(tokens)
    assert heads == [HEAD_BAR, HEAD_POS_BASE]
    assert key_states[1] == (TAP, NONE, NONE, NONE)
    assert len(heads) == len(tokens) == len(key_states)
    assert vocab_size() > max(heads)


def test_to_ids_rejects_out_of_range_pos():
    tokens = [Token(BAR), Token(POS, pos=R * 20, states=(TAP, NONE, NONE, NONE))]
    with pytest.raises(ValueError):
        to_ids(tokens, max_pos=R * 16)


def test_render_tokens_roundtrip(tmp_path):
    text = OSU_4_4 + "64,192,0,128,0,2000:0:0:0:0:\n448,192,250,1,0,0:0:0:0:\n"
    source = tmp_path / "src.osu"
    source.write_text(text, encoding="utf-8")
    schedule = schedule_of(text)
    out = tmp_path / "out.osu"

    notes = render_tokens_to_osu(source, encode_tokens(parse(text), schedule), out)

    assert len(notes) == 2
    rendered = parse(out.read_text(encoding="utf-8"))
    assert len(rendered.hit_objects) == 2
    assert rendered.timing_points[0].beat_length == 500
    assert sorted(rendered.column_of(o) for o in rendered.hit_objects) == [0, 3]


def test_notes_before_first_timing_point_roundtrip():
    text = OSU_4_4.replace("0,500,4,2,0,60,1,0", "1000,500,4,2,0,60,1,0") + (
        "64,192,500,1,0,0:0:0:0:\n"
    )
    beatmap = parse(text)
    schedule = schedule_of(text)
    assert first_bar_of(beatmap, schedule) == -1

    tokens = encode_tokens(beatmap, schedule)
    notes = decode_notes(tokens, schedule, first_bar=first_bar_of(beatmap, schedule))

    assert len(notes) == 1
    assert notes[0].column == 0
    assert round(schedule.time_at(notes[0].beat)) == 500


def test_first_audible_bar_skips_a_silent_leading_bar():
    # The first note is 5 ms before a 10 ms timing point, so nearly all of bar -1 is
    # zero-padded audio. Generation must start at bar 0 instead of decoding silence.
    text = OSU_4_4.replace(
        "0,500,4,2,0,60,1,0", "10,461.538461538462,4,2,0,60,1,0"
    ) + (
        "64,192,5,1,0,0:0:0:0:\n"
    )
    beatmap = parse(text)
    schedule = schedule_of(text)
    assert first_bar_of(beatmap, schedule) == -1
    assert first_audible_bar(schedule, -1) == 0


def test_first_audible_bar_keeps_a_real_lead_in():
    # Here bar -1 contains a full beat of real audio before the timing point, so the
    # pre-timing note is legitimate and must keep its bar.
    text = OSU_4_4.replace("0,500,4,2,0,60,1,0", "1000,500,4,2,0,60,1,0") + (
        "64,192,500,1,0,0:0:0:0:\n"
    )
    schedule = schedule_of(text)
    assert first_audible_bar(schedule, -1) == -1


def test_hold_tail_outranks_tap_at_same_cell():
    text = OSU_4_4 + (
        "64,192,0,128,0,1000:0:0:0:0:\n"
        "64,192,1000,1,0,0:0:0:0:\n"
    )
    schedule = schedule_of(text)
    notes = decode_notes(encode_tokens(parse(text), schedule), schedule)
    held = [n for n in notes if n.column == 0]
    assert len(held) == 1
    assert held[0].is_hold is True
    assert round(schedule.time_at(held[0].end_beat)) == 1000


def test_count_collisions_flags_shared_cells():
    clean = OSU_4_4 + "64,192,0,1,0,0:0:0:0:\n"
    assert count_collisions(parse(clean)) == 0

    duplicate = OSU_4_4 + (
        "64,192,0,1,0,0:0:0:0:\n"
        "64,192,0,1,0,0:0:0:0:\n"
    )
    assert count_collisions(parse(duplicate)) == 1

    hold_and_tap = OSU_4_4 + (
        "64,192,0,128,0,1000:0:0:0:0:\n"
        "64,192,1000,1,0,0:0:0:0:\n"
    )
    assert count_collisions(parse(hold_and_tap)) == 1


def test_from_ids_is_inverse_of_to_ids():
    text = OSU_4_4 + "64,192,0,1,0,0:0:0:0:\n192,192,250,1,0,0:0:0:0:\n"
    tokens = encode_tokens(parse(text))
    heads, states = to_ids(tokens)
    assert from_ids(heads, states) == tokens



