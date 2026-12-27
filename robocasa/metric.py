"""RoboCasa365 multi-task leaderboard. Resolve membership from canonical task files."""

import argparse
import json
import tomllib
from collections import defaultdict
from pathlib import Path
from statistics import fmean

SPLITS = ("atomic_seen", "composite_seen", "composite_unseen")


def score(rows):
    catalog = {}
    for path in Path(__file__).parent.glob("tasks/*/task.toml"):
        meta = tomllib.loads(path.read_text())["metadata"]["chamber"]
        if not meta.get("alias_of"):
            catalog[path.parent.name] = meta["tags"]
    tasks = defaultdict(list)
    warnings = []
    for row in rows:
        name = row["task_id"].split("/")[-1].lower()
        if not name.startswith("robocasa-"):
            name = "robocasa-" + name
        if name in catalog:
            tasks[name].append(
                row.get("status") != "error" and bool(row.get("success"))
            )
            if row.get("split", "pretrain") != "pretrain" and not warnings:
                warnings.append("Non-leaderboard kitchen split; expected pretrain")
    groups = defaultdict(list)
    for name, trials in tasks.items():
        for tag in catalog[name]:
            groups[tag].append(fmean(trials))
    n = len(groups["leaderboard_50"])
    if n != 50:
        warnings.append(f"Partial leaderboard coverage: {n}/50 tasks")
    return {
        "score": fmean(groups["leaderboard_50"]) if n else None,
        "leaderboard_tasks": n,
        "tasks": len(tasks),
        "by_split": {
            tag: fmean(groups[tag]) if groups[tag] else None for tag in SPLITS
        },
        "by_type": {
            tag: fmean(groups[tag]) for tag in ("atomic", "composite") if groups[tag]
        },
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
