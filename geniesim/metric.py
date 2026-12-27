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

if __package__:
    from .score_fields import native_progress
else:
    from score_fields import native_progress

NO_MONITOR = "no native PolicyDispatchBudget monitor"

TRACKS = {
    "season_i": {"if": 10, "manip": 10, "spatial": 8, "robust": 50},
    "season_ii": {"dexmanip": 10, "finemanip": 8, "wbc": 8, "crsemb": 24},
    "g1": {"s2r": 8},
}
BUDGET_FIELDS = {
    "policy": "POLICY_BUDGET_WEIGHTED",  # Accepted action dispatches.
    "agent": "AGENT_BUDGET_WEIGHTED",  # Inference calls, scored by the submission protocol.
}


def average(values, fields):
    return {k: fmean(v[k] for v in values) for k in fields}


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
        if row.get("status") in ("error", "missing") or row.get("valid") is False:
            excluded += 1
            continue
        native = row.get("native_scores", {})
        if not isinstance(native, dict):
            raise TypeError(f"{task}: expected a native_scores object")
        if native.get("valid") is False:
            excluded += 1
            continue
        raw = row.get("raw_score")
        e2e, ader = native_progress(
            native,
            success=row.get("success", False),
            raw_score=0 if raw is None else raw,
        )
        weighted = native.get(field)
        if category == "policy" and track == "dexmanip" and weighted is None:
            weighted = native.get("DEXHAND2_POLICY_BUDGET_WEIGHTED")
        if type(weighted) not in (float, int) or not 0 <= weighted <= 1:
            if weighted is not None:
                reason = "invalid budget"
            elif category == "agent":
                reason = "missing Agent submission evidence"
            elif track not in TRACKS["season_ii"]:
                reason = NO_MONITOR
            else:
                reason = "missing native Policy budget evidence"
            unavailable[reason].add(task)
        accepted.append((task, track, e2e, ader, weighted))
    details = None
    if unavailable:
        details = "; ".join(
            f"{reason}: {', '.join(sorted(tasks)[:5])}"
            + (f" (+{len(tasks) - 5} more)" if len(tasks) > 5 else "")
            for reason, tasks in sorted(unavailable.items())
        )
        if set(unavailable) != {NO_MONITOR}:
            raise ValueError(
                f"Official {category} scoring requires a finite {field} in [0, 1]. {details}"
            )
    return accepted, excluded, details


def score(rows, category="policy"):
    accepted, excluded, reason = _budget_preflight(rows, category)
    catalog = {p.parent.name for p in Path(__file__).parent.glob("tasks/*/task.toml")}
    groups = defaultdict(list)
    tasks = defaultdict(set)
    unbudgeted = set()
    for task, track, e2e, ader, weighted in accepted:
        tasks[track].add(task)
        points = {"e2e": 100 * e2e, "ader": 100 * ader}
        if weighted is None:
            unbudgeted.add(track)
        else:
            points["score"] = 100 * weighted
        groups[track].append(points)
    warnings = []
    if excluded:
        warnings.append(f"Excluded {excluded} missing, failed or invalid episodes.")
    result = {
        "category": category,
        "excluded": excluded,
        "warnings": warnings,
        "official_score_available": False,
    }
    for season, tracks in TRACKS.items():
        if not any(track in groups for track in tracks):
            continue
        complete = all(
            len(tasks[track]) == expected and tasks[track] <= catalog
            for track, expected in tracks.items()
        )
        available = complete and unbudgeted.isdisjoint(tracks)
        result["official_score_available"] |= available
        # Never average a subset of budget receipts in a diagnostic report.
        fields = (
            ("e2e", "ader") if reason and not available else ("score", "e2e", "ader")
        )
        breakdown = {}
        for track, expected in tracks.items():
            if episodes := groups.get(track):
                breakdown[track] = {
                    **average(episodes, fields),
                    "episodes": len(episodes),
                    "tasks": len(tasks[track]),
                    "expected": expected,
                }
        n = sum(v["tasks"] for v in breakdown.values())
        total = sum(tracks.values())
        if not complete:
            represented = sum(len(tasks[track] & catalog) for track in tracks)
            warnings.append(
                f"Partial {season} coverage: {represented}/{total} tasks. "
                "Means cover represented tracks and tasks only."
            )
        result[season] = {
            **average(breakdown.values(), fields),
            "official_score_available": available,
            "tasks": n,
            "expected": total,
            "by_track": breakdown,
        }
    if reason:
        if result["official_score_available"]:
            warnings.append(reason)
        else:
            result.update(status="diagnostic_only", reason=reason)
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
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    args.o.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
