"""Native progress contract shared by the simulator and offline scorer."""

from statistics import fmean


def _unit(value, field):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError(f"{field}: expected a finite number in [0, 1]")
    return value


def native_progress(scores, *, success=None, raw_score=None):
    """Validate each stage before averaging so invalid scores cannot cancel."""
    fallback = int(success) if type(success) is bool else success
    e2e = _unit(scores.get("E2E", fallback), "E2E")
    # Legacy journals may omit STEPS. An explicit empty list is a broken receipt.
    if "STEPS" not in scores and raw_score is not None:
        return e2e, _unit(raw_score, "ADER")
    steps = scores.get("STEPS", [])
    if not isinstance(steps, list):
        raise TypeError("STEPS: expected a list")
    if not steps:
        raise ValueError("STEPS: expected at least one stage")
    if not all(isinstance(step, dict) for step in steps):
        raise ValueError("STEPS: expected stage records")
    return e2e, fmean(_unit(step.get("score"), "STEPS.score") for step in steps)
