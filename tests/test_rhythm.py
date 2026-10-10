from vc4k.rhythm import match_onsets, merge_onset_reports, onset_report, onset_slots
from vc4k.tokenizer import BAR, NONE, POS, TAP, Token


def test_onset_slots_ignores_columns_and_uses_bar_spans():
    tokens = [
        Token(BAR),
        Token(POS, pos=12, states=(TAP, NONE, NONE, NONE)),
        Token(POS, pos=0, states=(NONE, NONE, NONE, TAP)),   # same row set, other column
        Token(BAR),
        Token(POS, pos=3, states=(TAP, TAP, NONE, NONE)),
    ]
    assert onset_slots(tokens, bar_slots=[192, 192]) == [12, 0, 195]
    assert onset_slots(tokens) == [12, 0, 3]                 # within-bar without spans


def test_match_onsets_honours_tolerance():
    assert match_onsets([0, 10], [0, 12], tolerance=0) == (1, 1, 1)
    assert match_onsets([0, 10], [0, 12], tolerance=2) == (2, 0, 0)


def test_onset_report_splits_recall_from_precision():
    report = onset_report([0, 10], [0, 12], tolerance=0)
    assert report["recall"] == 0.5          # one reference row missed -> under-generation
    assert report["precision"] == 0.5       # one spurious row -> over-prediction
    assert report["count_ratio"] == 1.0


def test_merge_onset_reports_is_micro():
    perfect = onset_report([0], [0])
    over = onset_report([10, 20, 30], [10])
    merged = merge_onset_reports([perfect, over])
    assert merged["tp"] == 2 and merged["fp"] == 2 and merged["fn"] == 0
    assert merged["precision"] == 0.5 and merged["recall"] == 1.0
