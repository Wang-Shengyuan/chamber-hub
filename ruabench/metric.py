"""RUABench 0.2.0. SDK seeds are not the leaderboard's frozen layouts."""

import argparse
import json
import tomllib
from collections import defaultdict
from pathlib import Path
from statistics import fmean

# ruabench/task/registry.py catalogue ranges 01–32, 33–42, 43–60, 61–65, 66–73.
TRACKS = {
    "single_arm_atomic": [
        "C-TR-01",
        "C-TR-02",
        "W-U15",
        "W-U17",
        "W-U12",
        "F-DEV-01",
        "D-LEAK-02",
        "L-DISTILL-01",
        "W-U01",
        "W-U02",
        "W-U03",
        "W-U07",
        "W-U08",
        "W-U14",
        "L-TITRATE-01",
        "L-EXTRACT-01",
        "BOOK-EXTRACT-01",
        "BASKET-RECOVER-01",
        "COLD-RETRIEVE-01",
        "CARTON-SHIP-01",
        "LID-PROP-01",
        "WORD-ASSEMBLY-01",
        "WIND-SHIELD-01",
        "BALL-REFLECT-01",
        "TRACK-CLEAR-01",
        "CUP-SEARCH-01",
        "PANCAKE-FLIP-01",
        "R-FOAM-01",
        "R-PICKLE-01",
        "R-ELECTRORECOVERY-01",
        "R-IRON-OXYGEN-01",
        "L-CARBONATE-01",
    ],
    "single_arm_compositional": [
        "TRACK-PACK-01",
        "CUP-BOUNCE-01",
        "C-ORDER-CARTON-LAPTOP",
        "C-BOWL-SETS",
        "C-EXTRACT-TITRATE",
        "C-PICKLE-IRON-OXYGEN",
        "DRAWER-DISPATCH-01",
        "W-CUP-RESCUE-01",
        "C-STEAK-SERVICE",
        "C-PROP-TOOL-SORT-01",
    ],
    "bimanual_gripper": [
        "B-TOOLBOX-01",
        "B-LABEL-UP-03",
        "B-COFFEE-01",
        "B-MATCH-LAMP-01",
        "B-KIT-COMPLETE-01",
        "B-ORDER-KIT-01",
        "B-ROT-INSERT-01",
        "B-LEGO-PYRAMID-CONVEYOR-01",
        "COLD-RETRIEVE-DUAL-01",
        "D-LEAK-02-DUAL",
        "W-U02-DUAL",
        "W-U15-DUAL",
        "BOOK-EXTRACT-DUAL-01",
        "B-WORD-ASSEMBLY-01",
        "B-CUP-SEARCH-01",
        "B-TOMATO-CONVEYOR-01",
        "W-U08-DUAL",
        "B-TRAY-BALL-01",
    ],
    "dual_dexterous": [
        "DX-EGG-01",
        "DX-JET-01",
        "DX-PETRI-01",
        "DX-TITRATE-01",
        "DX-TEA-01",
    ],
    "single_dexterous_fr3": [
        "W-U15-DEX",
        "D-LEAK-02-DEX",
        "W-U02-DEX",
        "W-U08-DEX",
        "BOOK-EXTRACT-01-DEX",
        "COLD-RETRIEVE-01-DEX",
        "WORD-ASSEMBLY-01-DEX",
        "CUP-SEARCH-01-DEX",
    ],
}


def average(values):
    return {
        key: fmean(v[key] for v in values)
        for key in ("milestone_score", "success_rate")
    }


def score(rows):
    lookup = {name: track for track, names in TRACKS.items() for name in names}
    ids = {}
    for path in Path(__file__).parent.glob("tasks/*/task.toml"):
        world = tomllib.loads(path.read_text())["metadata"]["chamber"]["world"]
        ids[path.parent.name] = world["adapter_kwargs"]["task_id"]
    configs, modes = defaultdict(list), set()
    for row in rows:
        name = row["task_id"].split("/")[-1]
        task = ids.get(name, name)
        if task not in lookup:
            raise ValueError(f"Unrecognized configuration: {name}")
        modes.add(row.get("mode", row.get("protocol", "offline")))
        ok = row.get("status") != "error"
        configs[task].append(
            {
                "milestone_score": float(row.get("raw_score") or 0) if ok else 0.0,
                "success_rate": float(ok and bool(row.get("success"))),
            }
        )
    groups = defaultdict(list)
    for name, values in configs.items():
        groups[lookup[name]].append(average(values))
    protocol = next(iter(modes), "offline") if len(modes) <= 1 else "mixed"
    warnings = []
    if protocol == "offline":
        warnings.append(
            "Offline SDK seeds do not reproduce the 1,095 frozen leaderboard layouts"
        )
    if len(configs) != 73:
        warnings.append(f"Partial coverage: {len(configs)}/73 configurations")
    return {
        "protocol": protocol,
        "configurations": len(configs),
        **(
            average([average(v) for v in configs.values()])
            if configs
            else {"milestone_score": None, "success_rate": None}
        ),
        "by_track": {k: average(v) for k, v in groups.items()},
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
