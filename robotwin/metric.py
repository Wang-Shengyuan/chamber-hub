"""RoboTwin 2.0. Report Easy and Hard independently and audit resampled scenes."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def score(rows):
    groups = {"demo_clean": defaultdict(list), "demo_randomized": defaultdict(list)}
    seen, warnings = set(), []
    for row in rows:
        task = row["task_id"]
        config = row.get("config_name", "demo_clean")
        if config not in groups:
            warnings.append(f"Unknown config_name {config} for {task}")
            continue
        groups[config][task].append(
            row.get("status") != "error" and bool(row.get("success"))
        )
        scene = row.get("scene_seed")
        key = (task, config, scene)
        if scene is not None:
            if key in seen:
                warnings.append(f"Duplicate scene_seed {scene} in {task} ({config})")
            seen.add(key)
    result = {}
    for config, tasks in groups.items():
        if tasks and len(tasks) != 50:
            warnings.append(f"Partial {config} coverage: {len(tasks)}/50 tasks")
        result[config] = {
            "difficulty": "Easy" if config == "demo_clean" else "Hard",
            "tasks": len(tasks),
            "success_rate": fmean(fmean(v) for v in tasks.values()) if tasks else None,
        }
    return {"by_config": result, "warnings": warnings}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", type=Path, required=True)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    with args.i.open() as stream:
        result = score(json.loads(line) for line in stream if line.strip())
    args.o.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
