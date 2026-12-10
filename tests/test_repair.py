from vc4k.osu_writer import Note
from vc4k.repair import min_gap_ms, repair_min_gaps


class FakeSchedule:
    def time_at(self, beat: float) -> float:
        return beat * 500.0  # 120 BPM


def test_min_gap_formula():
    assert min_gap_ms(0) == 100.0
    assert min_gap_ms(1) == 96.0
    assert min_gap_ms(5) == 60.0
    assert min_gap_ms(8) == 33.0
    assert min_gap_ms(9) == 30.0
    assert min_gap_ms(12) == 30.0


def test_removes_too_close_tap():
    notes = [Note(0.0, 0), Note(0.1, 0)]
    repaired, report = repair_min_gaps(notes, FakeSchedule(), 5, prefer_move=False)
    assert len(repaired) == 1
    assert report.removed == 1
    assert report.actions[0].reason == "tap_gap"


def test_moves_tap_to_free_column():
    notes = [Note(0.0, 0), Note(0.1, 0)]
    repaired, report = repair_min_gaps(notes, FakeSchedule(), 5)
    assert len(repaired) == 2
    assert {n.column for n in repaired} == {0, 1}
    assert report.moved == 1
    assert report.removed == 0


def test_keeps_safe_gap():
    notes = [Note(0.0, 0), Note(0.2, 0)]
    repaired, report = repair_min_gaps(notes, FakeSchedule(), 5, prefer_move=False)
    assert len(repaired) == 2
    assert report.removed == 0


def test_removes_too_close_hold_tail_note():
    hold = Note(0.0, 0, is_hold=True, end_beat=0.2)
    note = Note(0.3, 0)
    repaired, report = repair_min_gaps([hold, note], FakeSchedule(), 5, prefer_move=False)
    assert len(repaired) == 1
    assert repaired[0] is hold
    assert report.actions[0].reason == "hold_tail_gap"


def test_moves_note_after_hold_tail():
    hold = Note(0.0, 0, is_hold=True, end_beat=0.2)
    note = Note(0.3, 0)
    repaired, report = repair_min_gaps([hold, note], FakeSchedule(), 5)
    assert len(repaired) == 2
    assert {n.column for n in repaired} == {0, 1}
    assert report.moved == 1


def test_removes_hold_instead_of_moving_it():
    tap = Note(0.0, 0)
    hold = Note(0.1, 0, is_hold=True, end_beat=0.3)
    repaired, report = repair_min_gaps([tap, hold], FakeSchedule(), 5)
    assert len(repaired) == 1
    assert repaired[0] is tap
    assert report.removed == 1


def test_inside_hold_tap_can_move():
    hold = Note(0.0, 0, is_hold=True, end_beat=0.5)
    tap = Note(0.2, 0)
    repaired, report = repair_min_gaps([hold, tap], FakeSchedule(), 5)
    assert len(repaired) == 2
    assert {n.column for n in repaired} == {0, 1}
    assert report.moved == 1


def test_threshold_override():
    notes = [Note(0.0, 0), Note(0.1, 0)]
    repaired, report = repair_min_gaps(
        notes, FakeSchedule(), 5, threshold_ms=40.0, prefer_move=False,
    )
    assert len(repaired) == 2
    assert report.removed == 0
