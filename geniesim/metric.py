"""RoboColiseum season scores in points (0–100), with G1 reported independently.

The pinned SDK supplies PolicyDispatchBudget monitors for Season II Isaac
tasks and episode budgets for the five native DexHand 2 tasks. Season I and
G1 have no native monitors. They need externally scored budget evidence, as
does every Agent submission. Ordinary progress never supplies either budget.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

TRACKS = {
    "season_i": {"if": 10, "manip": 10, "spatial": 8, "robust": 50},
    "season_ii": {"dexmanip": 10, "finemanip": 8, "wbc": 8, "crsemb": 24},
    "g1": {"s2r": 8},
}
BUDGET_FIELDS = {
    "policy": "POLICY_BUDGET_WEIGHTED",  # Accepted action dispatches.
    "agent": "AGENT_BUDGET_WEIGHTED",  # Inference calls, scored by the submission protocol.
}


def average(values):
    return {k: fmean(v[k] for v in values) for k in ("score", "e2e", "ader")}


def _budget_preflight(rows, category):
    """Validate every eligible receipt before computing any track averages."""
    field = BUDGET_FIELDS[category]
    accepted = []
    unavailable = defaultdict(set)
    excluded = 0
    for row in rows:
        task = row["task_id"].split("/")[-1]
        track = task.split("_", 2)[1]
        if not any(track in group for group in TRACKS.values()):
            raise ValueError(f"Unknown track for {task}")
        native = row.get("native_scores") or {}
        if (
            row.get("status") in ("error", "missing")
            or row.get("valid") is False
            or native.get("valid") is False
        ):
            excluded += 1
            continue
        weighted = native.get(field)
        if category == "policy" and track == "dexmanip" and weighted is None:
            weighted = native.get("DEXHAND2_POLICY_BUDGET_WEIGHTED")
        if type(weighted) not in (float, int) or not 0 <= weighted <= 1:
            if weighted is not None:
                reason = "invalid budget"
            elif category == "agent":
                reason = "missing Agent submission evidence"
            elif track not in TRACKS["season_ii"]:
                reason = "no native PolicyDispatchBudget monitor"
            else:
                reason = "missing native Policy budget evidence"
            unavailable[reason].add(task)
            continue
        accepted.append((row, task, track, native, weighted))
    if unavailable:
        details = "; ".join(
            f"{reason}: {', '.join(sorted(tasks)[:5])}"
            + (f" (+{len(tasks) - 5} more)" if len(tasks) > 5 else "")
            for reason, tasks in sorted(unavailable.items())
        )
        raise ValueError(
            f"Official {category} scoring requires a finite {field} in [0, 1]. {details}"
        )
    return accepted, excluded


def score(rows, category="policy"):
    accepted, excluded = _budget_preflight(rows, category)
    groups = defaultdict(list)
    tasks = defaultdict(set)
    for row, task, track, native, weighted in accepted:
        e2e = float(native.get("E2E", row.get("success", False)))
        steps = native.get("STEPS") or []
        ader = (
            fmean(s["score"] for s in steps)
            if steps
            else float(row.get("raw_score") or 0)
        )
        if not (0 <= e2e <= 1 and 0 <= ader <= 1):
            raise ValueError(f"{task}: expected finite E2E and ADER in [0, 1]")
        tasks[track].add(task)
        groups[track].append(
            {"score": 100 * weighted, "e2e": 100 * e2e, "ader": 100 * ader}
        )
    warnings = []
    if excluded:
        warnings.append(f"Excluded {excluded} missing, failed or invalid episodes.")
    result = {"category": category, "excluded": excluded, "warnings": warnings}
    for season, tracks in TRACKS.items():
        breakdown = {}
        for track, expected in tracks.items():
            if episodes := groups.get(track):
                breakdown[track] = {
                    **average(episodes),
                    "episodes": len(episodes),
                    "tasks": len(tasks[track]),
                    "expected": expected,
                }
        if not breakdown:
            continue
        n = sum(v["tasks"] for v in breakdown.values())
        total = sum(tracks.values())
        if n != total:
            warnings.append(
                f"Partial {season} coverage: {n}/{total} tasks. Means cover represented tracks and tasks only."
            )
        result[season] = {
            **average(list(breakdown.values())),
            "tasks": n,
            "expected": total,
            "by_track": breakdown,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", type=Path, required=True)
    parser.add_argument("-o", type=Path, required=True)
    parser.add_argument("--category", choices=BUDGET_FIELDS, default="policy")
    args = parser.parse_args()
    try:
        with args.i.open() as stream:
            result = score(
                (json.loads(line) for line in stream if line.strip()), args.category
            )
    except ValueError as exc:
        parser.error(str(exc))
    args.o.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
