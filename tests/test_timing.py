from vc4k.osu import parse
from vc4k.timing import TimingSchedule

SAMPLE_4_4 = """osu file format v14

[General]
Mode: 3

[Difficulty]
CircleSize:4

[TimingPoints]
0,500,4,2,0,60,1,0

[HitObjects]
"""

SAMPLE_METER_CHANGE = """osu file format v14

[General]
Mode: 3

[Difficulty]
CircleSize:4

[TimingPoints]
0,500,4,2,0,60,1,0
2000,500,3,2,0,60,1,0

[HitObjects]
"""


def test_beat_conversions():
    schedule = TimingSchedule.from_beatmap(parse(SAMPLE_4_4))
    assert schedule.beat_at(0) == 0
    assert schedule.beat_at(500) == 1
    assert schedule.beat_at(250) == 0.5
    assert schedule.time_at(2) == 1000


def test_bar_and_beat_in_4_4():
    schedule = TimingSchedule.from_beatmap(parse(SAMPLE_4_4))
    assert schedule.bar_and_beat(0) == (0, 0)
    assert schedule.bar_and_beat(1) == (0, 1)
    assert schedule.bar_and_beat(4) == (1, 0)
    assert schedule.bar_and_beat(5.5) == (1, 1.5)


def test_meter_change_starts_new_bar():
    schedule = TimingSchedule.from_beatmap(parse(SAMPLE_METER_CHANGE))
    assert schedule.beat_at(2000) == 4
    assert schedule.bar_and_beat(4) == (1, 0)
    assert schedule.bar_and_beat(6) == (1, 2)
    assert schedule.bar_and_beat(7) == (2, 0)

def test_bar_start_beat_is_inverse_of_bar_and_beat():
    schedule = TimingSchedule.from_beatmap(parse(SAMPLE_4_4))
    assert schedule.meter_of_bar(0) == 4
    assert schedule.meter_of_bar(7) == 4
    for bar in (0, 1, 7):
        beat = schedule.bar_start_beat(bar)
        assert schedule.bar_and_beat(beat) == (bar, 0)


def test_bar_start_beat_with_meter_change():
    schedule = TimingSchedule.from_beatmap(parse(SAMPLE_METER_CHANGE))
    assert schedule.bar_start_beat(1) == 4
    assert schedule.bar_start_beat(2) == 7
    assert schedule.meter_of_bar(2) == 3
