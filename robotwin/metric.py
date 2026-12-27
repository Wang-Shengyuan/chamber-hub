"""RoboTwin 2.0. Report Easy and Hard independently and audit resampled scenes."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def _config_names(record):
    """Read only episode, plan and declared adapter settings, never a task default."""
    if record.get("config_name") is not None:
        yield record["config_name"]
    for key in ("reset_info", "plan", "metadata", "chamber", "world", "adapter_kwargs"):
        nested = record.get(key)
        if isinstance(nested, dict):
            yield from _config_names(nested)


def score(rows):
    groups = {"demo_clean": defaultdict(list), "demo_randomized": defaultdict(list)}
    seen, warnings = set(), []
    assignments = {}
    for row in rows:
        task = row["task_id"]
        # A failed or missing reset has no runtime config. Its planned difficulty
        # is still part of the denominator, even when it was the only trial.
        names = set(_config_names(row))
        if not names:
            raise ValueError(f"{task}: missing config_name in episode or plan")
        if len(names) != 1:
            raise ValueError(f"{task}: conflicting config_name values: {sorted(names)}")
        config = names.pop()
        if config not in groups:
            warnings.append(f"Unknown config_name {config} for {task}")
            continue
        groups[config][task].append(
            row.get("status", "ok") == "ok" and bool(row.get("success"))
        )
        info = row.get("reset_info") or {}
        scene = row.get("scene_seed")
        if scene is None:
            scene = info.get("scene_seed")
        if scene is not None:
            key = (task, config, int(scene))
            requested = row.get("requested_seed")
            if requested is None:
                requested = info.get("requested_seed", row.get("seed"))
            # A retry of the same episode is distinct from two planned episodes
            # silently using one scene. Failed trials still count as zero.
            if row.get("status", "ok") == "ok" and requested is not None:
                requested = int(requested)
                if assignments.setdefault(key, requested) != requested:
                    raise ValueError(
                        f"{task} ({config}): scene_seed {scene} reused across episodes"
                    )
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
    return {"by_config": result, "warnings": sorted(warnings)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", type=Path, required=True)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    with args.i.open() as stream:
        result = score(json.loads(line) for line in stream if line.strip())
    args.o.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
