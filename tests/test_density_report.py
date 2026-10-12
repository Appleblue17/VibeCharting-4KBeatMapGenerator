"""Unit tests for the burst/jack density diagnostic (helpers only; no model needed)."""
import importlib.util
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "density_report.py"
spec = importlib.util.spec_from_file_location("density_report", SCRIPT)
density = importlib.util.module_from_spec(spec)
spec.loader.exec_module(density)


def test_max_in_window_counts_rows_inside_a_beat():
    slots = np.array([0, 3, 6, 9, 48])
    assert density._max_in_window(slots, 48) == 4     # the first four are inside [0, 48)
    assert density._max_in_window(slots, 7) == 3      # 0, 3, 6
    assert density._max_in_window(np.array([]), 48) == 0


def test_longest_run_breaks_on_a_large_gap():
    assert density._longest_run(np.array([0, 3, 6, 20, 22]), 3) == 3
    assert density._longest_run(np.array([0, 3, 6, 20, 22]), 14) == 5
    assert density._longest_run(np.array([]), 3) == 0
    assert density._longest_run(np.array([7]), 3) == 1
