"""Equal-weight four-suite success rate. LIBERO-90 is diagnostic only."""

import argparse
import json
import tomllib
from collections import defaultdict
from pathlib import Path
from statistics import fmean

MAIN = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
ROOT = Path(__file__).parent
STATES = tomllib.loads((ROOT / "dataset.toml").read_text())["defaults"]["chamber"][
    "episode_space"
]["count"]


def _init_state(row):
    # Checkpoint journals store the adapter's init_state_idx as layout.
    info = row.get("reset_info") or {}
    indices = set()
    for index in (
        info.get("init_state_idx"),
        row.get("init_state_idx"),
        row.get("layout"),
    ):
        if index is None:
            continue
        if type(index) is not int or not 0 <= index < STATES:
            raise ValueError(f"{row['task_id']}: invalid init_state_idx {index!r}")
        indices.add(index)
    if len(indices) > 1:
        raise ValueError(f"{row['task_id']}: conflicting init_state_idx values")
    return next(iter(indices), None)


def score(rows):
    catalog = {
        path.parent.name: "libero_" + path.parent.parent.name
        for path in ROOT.glob("tasks/*/*/task.toml")
    }
    tasks = defaultdict(lambda: defaultdict(list))
    states = set()
    for row in rows:
        name = row["task_id"].split("/")[-1].replace("_", "-")
        suite = catalog.get(name)
        if not suite:
            continue
        ok = row.get("status", "ok") == "ok"
        tasks[suite][name].append(ok and bool(row.get("success")))
        if suite in MAIN and ok:
            index = _init_state(row)
            if index is None:
                continue
            if (name, index) in states:
                raise ValueError(f"{name}: repeated init_state_idx {index}")
            states.add((name, index))
    suites = {k: fmean(fmean(v) for v in group.values()) for k, group in tasks.items()}
    primary = [suites[k] for k in MAIN if k in suites]
    n = sum(len(tasks[k]) for k in MAIN)
    expected = 40 * STATES
    warnings = []
    if n != 40:
        warnings.append(f"Partial leaderboard coverage: {n}/40 tasks")
    trials = sum(len(v) for suite in MAIN for v in tasks[suite].values())
    if len(states) != expected or trials != expected:
        warnings.append(
            f"Expected one trial per init_state_idx: {len(states)}/{expected} "
            f"distinct completed states across {trials} trials"
        )
    return {
        "score": fmean(primary) if primary else None,
        "by_suite": suites,
        "leaderboard_tasks": n,
        "leaderboard_episodes": len(states),
        "official_score_available": not warnings,
        "warnings": warnings,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", type=Path, required=True)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    with args.i.open() as stream:
        result = score(json.loads(line) for line in stream if line.strip())
    args.o.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
