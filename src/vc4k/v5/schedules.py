"""Small training schedules for v5."""
from __future__ import annotations


def alignment_weight(step: int, *, start: float = 0.1, decay_steps: int = 2000,
                     stop_step: int | None = None) -> float:
    """Decaying attention-alignment weight.

    Linear decay is the default. ``stop_step`` provides the hard-threshold alternative: at or
    after that step the weight is zero even if the linear schedule has not reached zero.
    """
    if step < 0:
        raise ValueError("step must be >= 0")
    if stop_step is not None and step >= stop_step:
        return 0.0
    if decay_steps <= 0 or step >= decay_steps:
        return 0.0
    return max(0.0, float(start) * (1.0 - step / decay_steps))