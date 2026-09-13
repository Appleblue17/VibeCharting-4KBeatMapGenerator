from vc4k.osu import MANIA_MODE, parse

SAMPLE = """osu file format v14

[General]
AudioFilename: audio.mp3
Mode: 3

[Metadata]
Title:Test
Artist:Someone
Version:NM

[Difficulty]
CircleSize:4

[TimingPoints]
0,500,4,2,0,60,1,0
2000,500,3,2,0,60,1,0
-100,-50,4,2,0,60,0,0

[HitObjects]
64,192,0,1,0,0:0:0:0:
192,192,250,1,0,0:0:0:0:
320,192,500,128,0,1500:0:0:0:0:
448,192,750,1,0,0:0:0:0:
"""


def test_parse_header_and_metadata():
    bm = parse(SAMPLE)
    assert bm.format_version == 14
    assert bm.mode == MANIA_MODE
    assert bm.is_mania
    assert bm.keycount == 4
    assert bm.metadata["Title"] == "Test"


def test_timing_points_sorted_and_split():
    bm = parse(SAMPLE)
    assert [tp.time for tp in bm.timing_points] == [-100.0, 0.0, 2000.0]
    ups = bm.uninherited_timing_points
    assert [tp.time for tp in ups] == [0.0, 2000.0]
    assert ups[0].meter == 4
    assert ups[1].meter == 3


def test_hit_objects_and_columns():
    bm = parse(SAMPLE)
    assert len(bm.hit_objects) == 4
    hold = next(o for o in bm.hit_objects if o.is_hold)
    assert hold.time == 500
    assert hold.end_time == 1500
    assert [bm.column_of(o) for o in bm.hit_objects] == [0, 1, 2, 3]
