"""Stage 2 validation: tempo changes, meter changes, and triplets.

The tokenizer schema already supports all three; these tests pin the mapping so later changes
cannot silently break them (and they document the "every timing point starts a bar" convention).
"""
from vc4k.evaluate import evaluate_tokens, subdivision_of
from vc4k.osu import parse
from vc4k.timing import TimingSchedule
from vc4k.tokenizer import R, bar_pos, decode_notes, encode_tokens, first_bar_of

HEAD = """osu file format v14

[General]
AudioFilename: audio.mp3
Mode: 3

[Difficulty]
CircleSize:4

[TimingPoints]
{points}

[HitObjects]
{notes}
"""


def chart(points, notes):
    return parse(HEAD.format(points=points, notes=notes))


def tap(column, time_ms):
    return "{},192,{},1,0,0:0:0:0:\n".format(64 + column * 128, time_ms)


def cell_of_beat(schedule, beat):
    bar, beat_in_bar = schedule.bar_and_beat(beat)
    return bar, round(beat_in_bar * R)


def encoded_cells(beatmap, schedule):
    out = set()
    for obj in beatmap.hit_objects:
        out.add(bar_pos(schedule, obj.time) + (beatmap.column_of(obj),))
    return out


def decoded_cells(tokens, schedule, first_bar):
    return {cell_of_beat(schedule, note.beat) + (note.column,) for note in decode_notes(tokens, schedule, first_bar=first_bar)}


def roundtrip(beatmap, schedule):
    tokens = encode_tokens(beatmap, schedule)
    first_bar = first_bar_of(beatmap, schedule)
    assert decoded_cells(tokens, schedule, first_bar) == encoded_cells(beatmap, schedule)
    return tokens


def test_tempo_change_is_invertible_and_round_trips():
    beatmap = chart(
        "0,500,4,2,0,60,1,0\n2000,250,4,2,0,60,1,0\n",
        tap(0, 0) + tap(1, 2000) + tap(2, 2250),
    )
    schedule = TimingSchedule.from_beatmap(beatmap)
    assert schedule.beat_at(2000) == 4.0
    assert schedule.beat_at(2250) == 5.0
    assert schedule.time_at(5.0) == 2250
    tokens = roundtrip(beatmap, schedule)
    assert [bar_pos(schedule, obj.time) for obj in beatmap.hit_objects] == [(0, 0), (1, 0), (1, 48)]
    assert [token.pos for token in tokens if token.kind == "pos"] == [0, 0, 48]


def test_meter_change_changes_bar_lengths():
    beatmap = chart(
        "0,500,4,2,0,60,1,0\n2000,500,3,2,0,60,1,0\n",
        tap(0, 0) + tap(1, 2000) + tap(2, 3500),
    )
    schedule = TimingSchedule.from_beatmap(beatmap)
    assert schedule.meter_of_bar(0) == 4
    assert schedule.meter_of_bar(1) == 3
    assert schedule.bar_start_beat(1) == 4.0
    assert schedule.bar_start_beat(2) == 7.0
    assert schedule.time_at(7.0) == 3500
    roundtrip(beatmap, schedule)
    assert bar_pos(schedule, 3500) == (2, 0)


def test_three_four_meter():
    beatmap = chart("0,500,3,2,0,60,1,0\n", tap(0, 0) + tap(1, 1500))
    schedule = TimingSchedule.from_beatmap(beatmap)
    assert schedule.bar_start_beat(1) == 3.0
    assert bar_pos(schedule, 1500) == (1, 0)
    roundtrip(beatmap, schedule)


def test_triplets_land_on_third_beat_positions_and_round_trip():
    # 1/3 of a 500 ms beat is 166.7 ms; osu stores integer ms, so 167 and 333.
    beatmap = chart("0,500,4,2,0,60,1,0\n", tap(0, 167) + tap(1, 333) + tap(2, 500))
    schedule = TimingSchedule.from_beatmap(beatmap)
    assert subdivision_of(16) == "triplet-8th"
    assert [bar_pos(schedule, obj.time) for obj in beatmap.hit_objects] == [(0, 16), (0, 32), (0, 48)]
    tokens = roundtrip(beatmap, schedule)
    report = evaluate_tokens(tokens, tokens, first_bar=first_bar_of(beatmap, schedule))
    assert report.subdivisions["triplet-8th"] == (1.0, 2)


def test_timing_point_mid_bar_starts_a_new_bar():
    beatmap = chart(
        "0,500,4,2,0,60,1,0\n1500,400,4,2,0,60,1,0\n",
        tap(0, 0) + tap(1, 1500) + tap(2, 1900),
    )
    schedule = TimingSchedule.from_beatmap(beatmap)
    assert schedule.bar_start_beat(1) == 3.0          # beat 3 == 1500 ms
    assert schedule.bar_and_beat(3.0) == (1, 0.0)     # a new bar starts here
    assert schedule.bar_and_beat(2.5) == (0, 2.5)     # bar 0 is truncated to 3 beats
    roundtrip(beatmap, schedule)
