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


def micro_f1(predicted: set, reference: set) -> float:
    true_positive = len(predicted & reference)
    false_positive = len(predicted - reference)
    false_negative = len(reference - predicted)
    denominator = 2 * true_positive + false_positive + false_negative
    return 1.0 if denominator == 0 else 2 * true_positive / denominator


@dataclass
class Report:
    overall: float
    subdivisions: dict[str, tuple[float, int]] = field(default_factory=dict)
    n_predicted: int = 0
    n_reference: int = 0


def evaluate_tokens(predicted_tokens, reference_tokens, first_bar: int = 0) -> Report:
    """Micro-F1 of predicted vs reference tokens, overall and per subdivision."""
    predicted = events(predicted_tokens, first_bar)
    reference = events(reference_tokens, first_bar)
    labels = {subdivision_of(pos) for _, pos, _, _ in predicted | reference}
    report = Report(
        overall=micro_f1(predicted, reference),
        n_predicted=len(predicted),
        n_reference=len(reference),
    )
    for label in sorted(labels):
        p = {e for e in predicted if subdivision_of(e[1]) == label}
        r = {e for e in reference if subdivision_of(e[1]) == label}
        report.subdivisions[label] = (micro_f1(p, r), len(r))
    return report


def format_report(report: Report) -> str:
    lines = [
        "overall micro-F1 {:.4f}  (predicted {} / reference {})".format(
            report.overall, report.n_predicted, report.n_reference
        )
    ]
    for label, (score, count) in sorted(report.subdivisions.items()):
        lines.append("  {:<12s} {:.4f}  n={}".format(label, score, count))
    return "\n".join(lines)
