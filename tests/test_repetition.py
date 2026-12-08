from vc4k.repetition import (
    is_loop_repeat,
    loop_cuts,
    identical_runs,
    loop_cut_rows,
    loop_repeats,
    ngram_stats,
    random_cuts,
    tandem_repeat_stats,
    tandem_repeats,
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


def _motif(period, repeats):
    return [(12 + index, (index % 4,)) for index in range(period)] * repeats


def test_tandem_finds_short_period_not_divisible_by_sixteen():
    rows = _motif(period=6, repeats=20)
    stats = tandem_repeat_stats(rows, min_repeats=3.0, min_span=16)
    assert stats is not None
    assert stats.period == 6
    assert stats.repeats == 20
    assert stats.coverage == 1.0


def test_tandem_finds_long_period_with_few_repeats():
    rows = _motif(period=16, repeats=5)
    stats = tandem_repeat_stats(rows, min_repeats=3.0, min_span=16)
    assert stats is not None
    assert stats.period == 16
    assert stats.repeats == 5


def test_tandem_ignores_plain_two_repeat_block():
    rows = _motif(period=16, repeats=2)
    assert tandem_repeat_stats(rows, min_repeats=3.0, min_span=16) is None
    stats = tandem_repeat_stats(rows, min_repeats=2.0, min_span=16)
    assert stats is not None
    assert stats.repeats == 2


def test_tandem_prefers_the_smallest_period():
    rows = _motif(period=6, repeats=10)
    candidates = tandem_repeats(rows, min_repeats=3.0, min_span=16)
    starts = [candidate for candidate in candidates if candidate.span == len(rows)]
    assert starts
    assert min(candidate.period for candidate in starts) == 6
    assert starts[0].period == 6


def test_loop_cuts_land_inside_a_repeated_run():
    heads, states = _period_two_stream(bars=6)
    cuts = loop_cuts(heads, states, n_bars=6, bar_slots=[192] * 6, min_repeats=3.0)
    assert cuts
    assert all(1 <= cut < 6 for cut in cuts)
    assert 2 in cuts  # content bar 2 is inside the repeated run


def test_random_cuts_are_legal_and_sorted():
    cuts = random_cuts(8, 4, __import__("random").Random(0))
    assert len(cuts) == 4
    assert cuts == sorted(cuts)
    assert all(1 <= cut < 8 for cut in cuts)


def test_tiered_rule_flags_short_loop():
    stats = tandem_repeat_stats(_motif(period=6, repeats=10), min_repeats=3.0)
    assert is_loop_repeat(stats)


def test_tiered_rule_rejects_two_repeats_and_long_sections():
    assert not is_loop_repeat(tandem_repeat_stats(_motif(period=16, repeats=2)))
    assert not is_loop_repeat(tandem_repeat_stats(_motif(period=32, repeats=4)))
    assert is_loop_repeat(tandem_repeat_stats(_motif(period=32, repeats=5)))


def test_loop_repeats_filters_by_tier():
    flagged = loop_repeats(_motif(period=6, repeats=10), min_repeats=3.0)
    assert flagged
    assert all(is_loop_repeat(repeat) for repeat in flagged)
    assert loop_repeats(_motif(period=16, repeats=2), min_repeats=3.0) == []


def test_identical_runs_ignore_the_gap():
    rows = [(index, (0, 1)) for index in range(10)]
    runs = identical_runs(rows, min_len=8)
    assert len(runs) == 1
    assert runs[0].length == 10
    assert runs[0].columns == (0, 1)


def test_identical_run_shorter_than_limit_is_ignored():
    rows = [(index % 4, (0, 1)) for index in range(7)]
    assert identical_runs(rows, min_len=8) == []


def test_loop_cuts_include_a_gap_varying_identical_run():
    heads, states = [HEAD_BAR, HEAD_BAR], [[NONE] * 4, [NONE] * 4]
    for row in range(10):
        heads.append(HEAD_POS_BASE + row * 12 + (row % 3))
        states.append([TAP, TAP, NONE, NONE])
    cuts = loop_cuts(heads, states, n_bars=2, bar_slots=[192, 192], min_identical=8)
    assert 1 in cuts


def test_loop_cut_rows_have_before_inside_and_after():
    rows = [(12, (3,))] + [(12 + index, (index % 4,)) for index in range(6)] * 10
    cuts = loop_cut_rows(rows, min_identical=8, min_span=16, min_repeats=3)
    assert cuts["before"]
    assert cuts["inside"]
    assert cuts["after"]
    assert cuts["before"][0] == 0


def test_loop_cut_rows_follow_the_human_break_not_a_fixed_repeat_count():
    # The model holds one chord for 20 rows; the human holds it for 16 then changes.  The old
    # 2-6-repeat cuts would target a continuation that is still the run, teaching the model to
    # keep it.  With the human rows supplied, the cuts approach the point where the human leaves.
    rows = [(12, (0, 1, 2, 3))] * 20
    human = [(index * 12, (0, 1, 2, 3) if index < 16 else (0,)) for index in range(20)]
    cuts = loop_cut_rows(
        rows, min_identical=8, min_span=16, min_repeats=3,
        row_slots=[index * 12 for index in range(20)], human_rows=human)
    assert 9 in cuts["inside"]   # approach
    assert 15 in cuts["inside"]  # the human break
    assert 19 in cuts["inside"]  # recovery after looping too long
    assert cuts["entry"] == []


def test_loop_cut_rows_entry_after_first_row_when_human_breaks_immediately():
    # Human leaves the chord immediately: the earliest correction is the entry cut after one row.
    rows = [(12, (0, 1, 2, 3))] * 20
    human = [(index * 12, (0, 1, 2, 3) if index == 0 else (0,)) for index in range(20)]
    cuts = loop_cut_rows(
        rows, min_identical=8, min_span=16, min_repeats=3,
        row_slots=[index * 12 for index in range(20)], human_rows=human)
    assert cuts["entry"] == [0]
    assert 0 not in cuts["inside"]
    # Human breaks immediately; later cuts are recovery states after over-looping.
    assert 1 in cuts["inside"]
    assert 6 in cuts["inside"]
