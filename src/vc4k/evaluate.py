"""Evaluation metrics for generated charts.

Subdivision-stratified micro-F1 over chart events, in the spirit of GOCT's counter
(external/goct_ismir2023/code/counter/osu4kcounter.py): an event is a (bar, pos, column, kind)
tuple, and events are grouped by the note value implied by their position within the beat.

kind is tap / hold-head / hold-tail; hold-body is informational and excluded, matching the render
rule in LITERATURE-REVIEW.md section 7.4.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import gcd

from .tokenizer import BAR, HOLD_HEAD, HOLD_TAIL, POS, R, TAP

_KIND_NAMES = {TAP: "tap", HOLD_HEAD: "hold-head", HOLD_TAIL: "hold-tail"}
SUBDIVISION_NAMES = {
    1: "quarter",
    2: "8th",
    3: "triplet-8th",
    4: "16th",
    5: "20th",
    6: "24th",
    7: "28th",
    8: "32nd",
    12: "48th",
    16: "64th",
    24: "96th",
    48: "128th",
}

Event = tuple[int, int, int, str]


def subdivision_of(pos: int) -> str:
    """Note value implied by a position within a beat (pos = 0 is the downbeat)."""
    denominator = R // gcd(pos % R, R)
    return SUBDIVISION_NAMES.get(denominator, "1/{}".format(denominator))


def events(tokens, first_bar: int = 0) -> set[Event]:
    """Chart events as (bar, pos, column, kind); excludes informational hold-body."""
    out: set[Event] = set()
    bar = first_bar - 1
    for token in tokens:
        if token.kind == BAR:
            bar += 1
        elif token.kind == POS:
            for column, state in enumerate(token.states):
                name = _KIND_NAMES.get(state)
                if name is not None:
                    out.add((bar, token.pos, column, name))
    return out


def counts(predicted: set, reference: set) -> tuple[int, int, int]:
    """Return (true positive, false positive, false negative) for two event sets."""
    return (
        len(predicted & reference),
        len(predicted - reference),
        len(reference - predicted),
    )


def micro_f1_from_counts(true_positive: int, false_positive: int, false_negative: int) -> float:
    denominator = 2 * true_positive + false_positive + false_negative
    return 1.0 if denominator == 0 else 2 * true_positive / denominator


def micro_f1(predicted: set, reference: set) -> float:
    return micro_f1_from_counts(*counts(predicted, reference))


@dataclass
class Report:
    overall: float
    subdivisions: dict[str, tuple[float, int]] = field(default_factory=dict)
    n_predicted: int = 0
    n_reference: int = 0
    total_counts: tuple[int, int, int] = (0, 0, 0)
    counts_by_subdivision: dict[str, tuple[int, int, int]] = field(default_factory=dict)


def evaluate_tokens(predicted_tokens, reference_tokens, first_bar: int = 0) -> Report:
    """Micro-F1 of predicted vs reference tokens, overall and per subdivision."""
    predicted = events(predicted_tokens, first_bar)
    reference = events(reference_tokens, first_bar)
    labels = sorted({subdivision_of(pos) for _, pos, _, _ in predicted | reference})
    report = Report(
        overall=micro_f1(predicted, reference),
        n_predicted=len(predicted),
        n_reference=len(reference),
        total_counts=counts(predicted, reference),
    )
    for label in labels:
        p = {e for e in predicted if subdivision_of(e[1]) == label}
        r = {e for e in reference if subdivision_of(e[1]) == label}
        report.subdivisions[label] = (micro_f1(p, r), len(r))
        report.counts_by_subdivision[label] = counts(p, r)
    return report


def merge_reports(reports) -> Report:
    """Aggregate per-example reports into one micro-F1 (sum TP/FP/FN per subdivision).

    Per-example F1 averaged over songs is dominated by short charts; summing the counts first
    gives the corpus-level micro-F1 the stratified counter is defined on.
    """
    total = [0, 0, 0]
    by_label: dict[str, list[int]] = {}
    n_predicted = n_reference = 0
    for report in reports:
        for index in range(3):
            total[index] += report.total_counts[index]
        n_predicted += report.n_predicted
        n_reference += report.n_reference
        for label, values in report.counts_by_subdivision.items():
            accumulator = by_label.setdefault(label, [0, 0, 0])
            for index in range(3):
                accumulator[index] += values[index]
    merged = Report(
        overall=micro_f1_from_counts(*total),
        n_predicted=n_predicted,
        n_reference=n_reference,
        total_counts=tuple(total),
    )
    for label, values in by_label.items():
        counts_tuple = tuple(values)
        merged.counts_by_subdivision[label] = counts_tuple
        merged.subdivisions[label] = (
            micro_f1_from_counts(*counts_tuple), counts_tuple[0] + counts_tuple[2]
        )
    return merged


def format_report(report: Report) -> str:
    lines = [
        "overall micro-F1 {:.4f}  (predicted {} / reference {})".format(
            report.overall, report.n_predicted, report.n_reference
        )
    ]
    for label, (score, count) in sorted(report.subdivisions.items()):
        lines.append("  {:<12s} {:.4f}  n={}".format(label, score, count))
    return "\n".join(lines)
