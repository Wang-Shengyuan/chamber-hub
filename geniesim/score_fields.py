"""Native progress contract shared by the simulator and offline scorer."""

from statistics import fmean


def _unit(value, field):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{field}: expected a finite number in [0, 1]")
    return value


def native_progress(e2e, steps, raw_score=0.0):
    """Validate each stage before averaging so invalid scores cannot cancel."""
    e2e = _unit(e2e, "E2E")
    if not isinstance(steps, list):
        raise TypeError("STEPS: expected a list")
    if not steps:
        return e2e, _unit(raw_score, "ADER")
    if not all(isinstance(step, dict) for step in steps):
        raise ValueError("STEPS: expected stage records")
    return e2e, fmean(_unit(step.get("score"), "STEPS.score") for step in steps)
