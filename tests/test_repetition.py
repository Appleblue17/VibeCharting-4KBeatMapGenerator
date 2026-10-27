from vc4k.repetition import (
    loop_cuts,
    ngram_stats,
    random_cuts,
    token_row_tokens,
)
from vc4k.tokenizer import HEAD_BAR, HEAD_POS_BASE, NONE, TAP


def _period_two_stream(bars=6, rows_per_bar=8):
    heads, states = [], []
    for bar in range(bars):
        heads.append(HEAD_BAR)
        states.append([NONE, NONE, NONE, NONE])
        for row in range(rows_per_bar):
            heads.append(HEAD_POS_BASE + row * 24)
            if row % 2 == 0:
                states.append([TAP, TAP, NONE, NONE])
            else:
                states.append([NONE, NONE, TAP, TAP])
    return heads, states


def test_token_rows_are_rhythm_aware_and_periodic():
    heads, states = _period_two_stream()
    rows, bars = token_row_tokens(heads, states, bar_slots=[192] * 6)
    assert rows[0] == (0, (0, 1))
    assert rows[1] == (24, (2, 3))
    assert rows[2] == (24, (0, 1))
    stats = ngram_stats(rows, k=8, min_count=2)
    assert stats is not None
    assert stats.count >= 2
    assert stats.coverage > 0.5
    assert bars[-1] == 5


def test_single_occurrence_has_zero_repeat_coverage():
    rows = [(12, (0,)), (12, (1,)), (12, (2,)), (12, (3,))]
    stats = ngram_stats(rows, k=4, min_count=2)
    assert stats is not None
    assert stats.count == 1
    assert stats.repeat_coverage == 0.0
    assert stats.coverage == 1.0


def test_loop_cuts_land_inside_a_repeated_run():
    heads, states = _period_two_stream(bars=6)
    cuts = loop_cuts(heads, states, n_bars=6, bar_slots=[192] * 6, k=4, min_count=2)
    assert cuts
    assert all(1 <= cut < 6 for cut in cuts)
    assert 2 in cuts  # content bar 2 is inside the repeated run


def test_random_cuts_are_legal_and_sorted():
    cuts = random_cuts(8, 4, __import__("random").Random(0))
    assert len(cuts) == 4
    assert cuts == sorted(cuts)
    assert all(1 <= cut < 8 for cut in cuts)
