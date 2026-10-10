"""Row-level (onset) rhythm metrics.

evaluate.py keys every event by (bar, pos, column, kind), so a chart that keeps the right rhythm but
places it on other columns - or chooses a different valid rhythm - is scored as wrong. That measures
fidelity to one reference, not the failures that actually matter here: under-generation, music
tracking, and notes over silence. These helpers compare only row onsets: the global grid slots where
any note occurs. Columns and key states are ignored.

Recall is the under-generation signal, precision the over-prediction signal, and count_ratio the raw
rows-generated / rows-reference number.
"""
from __future__ import annotations

from .tokenizer import BAR, POS


def onset_slots(tokens, bar_slots=None) -> list[int]:
    """Global 1/48-beat slot of every POS row, columns ignored.

    bar_slots (the per-bar spans from dataset.bar_slot_spans) makes the index global across bars;
    without it positions are only comparable within their own bar.
    """
    slots: list[int] = []
    bar = -1
    offset = 0
    for token in tokens:
        if token.kind == BAR:
            bar += 1
            if bar_slots is not None and 0 <= bar - 1 < len(bar_slots):
                offset += bar_slots[bar - 1]
        elif token.kind == POS:
            slots.append(offset + token.pos)
    return slots


def match_onsets(predicted, reference, tolerance: int = 0):
    """Greedy nearest matching of two slot lists: (true positive, false positive, false negative).

    tolerance is in 1/48-beat slots, so tolerance=1 forgives a one-grid-step timing difference
    while still rejecting a wrong rhythm.
    """
    pred, ref = sorted(predicted), sorted(reference)
    i = j = tp = 0
    while i < len(pred) and j < len(ref):
        if abs(pred[i] - ref[j]) <= tolerance:
            tp += 1
            i += 1
            j += 1
        elif pred[i] < ref[j]:
            i += 1
        else:
            j += 1
    return tp, len(pred) - tp, len(ref) - tp


def onset_report(predicted, reference, tolerance: int = 0) -> dict:
    """Precision/recall/F1 and the count ratio for two onset sets."""
    tp, fp, fn = match_onsets(predicted, reference, tolerance)
    denominator = 2 * tp + fp + fn
    return {
        "tolerance": tolerance,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 1.0 if denominator == 0 else 2 * tp / denominator,
        "predicted": len(predicted), "reference": len(reference),
        "count_ratio": len(predicted) / len(reference) if reference else 0.0,
    }


def merge_onset_reports(reports) -> dict:
    """Sum tp/fp/fn across charts and then compute the ratios (micro, not macro)."""
    tp = sum(report["tp"] for report in reports)
    fp = sum(report["fp"] for report in reports)
    fn = sum(report["fn"] for report in reports)
    predicted = sum(report["predicted"] for report in reports)
    reference = sum(report["reference"] for report in reports)
    denominator = 2 * tp + fp + fn
    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 1.0 if denominator == 0 else 2 * tp / denominator,
        "predicted": predicted, "reference": reference,
        "count_ratio": predicted / reference if reference else 0.0,
    }
