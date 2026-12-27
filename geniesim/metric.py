"""RoboColiseum season scores in points (0–100), with G1 reported independently."""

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


def score(rows, category="policy"):
    field = BUDGET_FIELDS[category]
    groups = defaultdict(list)
    tasks = defaultdict(set)
    excluded = 0
    for row in rows:
        task = row["task_id"].split("/")[-1]
        track = task.split("_", 2)[1]
        if not any(track in group for group in TRACKS.values()):
            raise ValueError(f"Unknown track for {task}")
        native = row.get("native_scores") or {}
        if (
            row.get("status") == "error"
            or row.get("valid") is False
            or native.get("valid") is False
        ):
            excluded += 1
            continue
        weighted = native.get(field)
        if category == "policy" and weighted is None:
            weighted = native.get("DEXHAND2_POLICY_BUDGET_WEIGHTED")
        if type(weighted) not in (float, int) or not 0 <= weighted <= 1:
            raise ValueError(
                f"{task}: official {category} scoring requires a finite {field} in [0, 1]"
            )
        e2e = float(native.get("E2E", row.get("success", False)))
        steps = native.get("STEPS") or []
        ader = (
            fmean(s["score"] for s in steps)
            if steps
            else float(row.get("raw_score") or 0)
        )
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
    with args.i.open() as stream:
        result = score(
            (json.loads(line) for line in stream if line.strip()), args.category
        )
    args.o.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
