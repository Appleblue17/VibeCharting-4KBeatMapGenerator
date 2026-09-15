from vc4k.evaluate import (
    counts,
    evaluate_tokens,
    events,
    format_report,
    merge_reports,
    micro_f1,
    subdivision_of,
)
from vc4k.tokenizer import (
    BAR,
    EOS,
    HOLD_BODY,
    HOLD_HEAD,
    HOLD_TAIL,
    NONE,
    POS,
    TAP,
    Token,
)


def row(pos, states):
    return Token(POS, pos=pos, states=states)


def test_subdivision_of():
    assert subdivision_of(0) == "quarter"
    assert subdivision_of(24) == "8th"
    assert subdivision_of(16) == "triplet-8th"
    assert subdivision_of(12) == "16th"
    assert subdivision_of(8) == "24th"
    assert subdivision_of(6) == "32nd"


def test_events_excludes_body_and_distinguishes_bars():
    tokens = [
        Token(BAR),
        row(0, (TAP, NONE, NONE, NONE)),
        Token(BAR),
        row(0, (TAP, HOLD_HEAD, HOLD_BODY, HOLD_TAIL)),
        Token(EOS),
    ]
    found = events(tokens)
    assert (0, 0, 0, "tap") in found
    assert (1, 0, 0, "tap") in found
    assert (1, 0, 1, "hold-head") in found
    assert (1, 0, 3, "hold-tail") in found
    assert all(kind != "hold-body" for *_rest, kind in found)


def test_micro_f1_cases():
    assert micro_f1(set(), set()) == 1.0
    assert micro_f1({(0, 0, 0, "tap")}, {(0, 0, 0, "tap")}) == 1.0
    assert micro_f1({(0, 0, 0, "tap")}, set()) == 0.0
    assert micro_f1(set(), {(0, 0, 0, "tap")}) == 0.0
    # one true positive, one false positive, one false negative -> 2/4
    pred = {(0, 0, 0, "tap"), (0, 24, 1, "tap")}
    ref = {(0, 0, 0, "tap"), (0, 12, 2, "tap")}
    assert micro_f1(pred, ref) == 0.5


def test_evaluate_tokens_stratifies_by_subdivision():
    ref = [Token(BAR), row(0, (TAP, NONE, NONE, NONE)), row(24, (TAP, NONE, NONE, NONE)), Token(EOS)]
    pred = [Token(BAR), row(0, (TAP, NONE, NONE, NONE)), Token(EOS)]

    report = evaluate_tokens(pred, ref)

    assert report.n_reference == 2
    assert report.n_predicted == 1
    assert abs(report.overall - 2 / 3) < 1e-9   # 1 TP, 1 FN
    assert report.subdivisions["quarter"] == (1.0, 1)
    assert report.subdivisions["8th"] == (0.0, 1)


def test_counts_and_merge_reports_aggregate_per_subdivision():
    ref1 = [Token(BAR), row(0, (TAP, NONE, NONE, NONE)), row(24, (TAP, NONE, NONE, NONE)), Token(EOS)]
    pred1 = [Token(BAR), row(0, (TAP, NONE, NONE, NONE)), Token(EOS)]
    assert counts(events(pred1), events(ref1)) == (1, 0, 1)

    ref2 = [Token(BAR), row(12, (TAP, NONE, NONE, NONE)), Token(EOS)]
    merged = merge_reports([evaluate_tokens(pred1, ref1), evaluate_tokens(ref2, ref2)])

    assert merged.total_counts == (2, 0, 1)          # quarter + 16th hit, 8th missed
    assert abs(merged.overall - 4 / 5) < 1e-9
    assert merged.n_predicted == 2
    assert merged.n_reference == 3
    assert merged.subdivisions["quarter"] == (1.0, 1)
    assert merged.subdivisions["8th"] == (0.0, 1)
    assert merged.subdivisions["16th"] == (1.0, 1)


def test_format_report_mentions_overall():
    report = evaluate_tokens([Token(EOS)], [Token(EOS)])
    assert "overall micro-F1 1.0000" in format_report(report)
