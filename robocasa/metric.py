"""RoboCasa365 multi-task leaderboard. Resolve membership from canonical task files."""

import argparse
import json
import tomllib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

SPLITS = ("atomic_seen", "composite_seen", "composite_unseen")
DEFAULTS = tomllib.loads(Path(__file__).with_name("dataset.toml").read_text())[
    "defaults"
]["chamber"]
KITCHEN_SPLIT = DEFAULTS["episode_space"]["official_fields"]["split"]
TRIALS = DEFAULTS["episode_space"]["count"]


def _splits(record):
    if "split" in record:
        yield record["split"]
    for key in (
        "reset_info",
        "protocol_fields",
        "plan",
        "metadata",
        "chamber",
        "world",
        "adapter_kwargs",
    ):
        nested = record.get(key)
        if isinstance(nested, dict):
            yield from _splits(nested)


def _split(row):
    splits = _splits(row)
    split = next(splits, DEFAULTS["world"]["adapter_kwargs"]["split"])
    if any(type(other) is not type(split) or other != split for other in splits):
        raise ValueError(f"{row['task_id']}: conflicting splits")
    return split


def _trial(row):
    # The sampler uses the actual seed, never the finite-space slot modulo 50.
    indices = set()
    for source in (row, row.get("reset_info") or {}):
        for key in ("trial_index", "actual_seed", "seed", "requested_seed"):
            value = source.get(key)
            if value is None:
                continue
            if type(value) is not int:
                raise ValueError(f"{row['task_id']}: invalid {key} {value!r}")
            indices.add(value)
    if len(indices) != 1:
        raise ValueError(f"{row['task_id']}: missing or conflicting trial index")
    index = indices.pop()
    return index if 0 <= index < TRIALS else None


def score(rows):
    catalog = {}
    for path in Path(__file__).parent.glob("tasks/*/task.toml"):
        meta = tomllib.loads(path.read_text())["metadata"]["chamber"]
        if not meta.get("alias_of"):
            catalog[path.parent.name] = meta["tags"]
    tasks = defaultdict(dict)
    excluded = Counter()
    for row in rows:
        name = row["task_id"].split("/")[-1].lower()
        if not name.startswith("robocasa-"):
            name = "robocasa-" + name
        if name not in catalog:
            continue
        trial = _trial(row)
        if _split(row) != KITCHEN_SPLIT:
            excluded[f"kitchen split other than {KITCHEN_SPLIT}"] += 1
            continue
        if trial is None:
            excluded[f"seed outside [0, {TRIALS})"] += 1
            continue
        if trial in tasks[name]:
            raise ValueError(f"{name}: repeated trial_index {trial}")
        tasks[name][trial] = row.get("status", "ok") == "ok" and bool(
            row.get("success")
        )
    warnings = [
        f"Excluded {count} diagnostic episodes: {reason}"
        for reason, count in sorted(excluded.items())
    ]
    groups = defaultdict(list)
    for name, trials in tasks.items():
        for tag in catalog[name]:
            groups[tag].append(fmean(trials.values()))
    n = len(groups["leaderboard_50"])
    episodes = sum(
        len(trials)
        for name, trials in tasks.items()
        if "leaderboard_50" in catalog[name]
    )
    if n != 50:
        warnings.append(f"Partial leaderboard coverage: {n}/50 tasks")
    return {
        "score": fmean(groups["leaderboard_50"]) if n else None,
        "leaderboard_tasks": n,
        "leaderboard_episodes": episodes,
        "official_score_available": n == 50 and episodes == 50 * TRIALS,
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
