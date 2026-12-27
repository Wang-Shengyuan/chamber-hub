"""Equal-weight four-suite success rate. LIBERO-90 is diagnostic only."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

MAIN = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def score(rows):
    tasks = defaultdict(lambda: defaultdict(list))
    for row in rows:
        name = row["task_id"].split("/")[-1]
        suite = next(
            (
                s
                for s in (*MAIN, "libero_90")
                if s in row.get("tags", [])
                or name.replace("-", "_").startswith(s + "_")
            ),
            None,
        )
        if suite:
            tasks[suite][name].append(
                row.get("status") != "error" and bool(row.get("success"))
            )
    suites = {k: fmean(fmean(v) for v in group.values()) for k, group in tasks.items()}
    primary = [suites[k] for k in MAIN if k in suites]
    n = sum(len(tasks[k]) for k in MAIN)
    return {
        "score": fmean(primary) if primary else None,
        "by_suite": suites,
        "leaderboard_tasks": n,
        "warnings": [] if n == 40 else [f"Partial leaderboard coverage: {n}/40 tasks"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", type=Path, required=True)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    with args.i.open() as stream:
        result = score(json.loads(line) for line in stream if line.strip())
    args.o.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
