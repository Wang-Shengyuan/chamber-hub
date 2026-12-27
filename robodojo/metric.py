"""RoboDojo 2424484 scripts/internal/summarize_result.py, with partial diagnostics."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

# "Open" in the upstream overview is Open-Vocabulary.
DIMENSIONS = {
    "Generalization": [
        "stack_bowls",
        "push_T",
        "pack_objects_into_box",
        "fold_clothes",
        "hang_mugs",
        "sweep_blocks",
        "pour_liquid_into_cup",
        "make_toast",
        "arrange_largest_number",
        "sort_nesting_dolls_by_size",
        "store_laptop_and_headphones",
        "stack_blocks",
    ],
    "Precision": [
        "fasten_screws",
        "plug_in_charger",
        "insert_tubes",
        "pour_balls_into_vase",
        "play_Xylophone",
        "deposit_coin",
        "insert_key",
        "build_tower",
    ],
    "Long-Horizon": [
        "put_bottles_into_dustbin",
        "fill_pen_holder",
        "classify_objects",
        "play_tic_tac_toe",
        "fill_egg_holder",
        "organize_table",
        "make_kong",
        "play_stacking_toy",
    ],
    "Memory": [
        "cover_blocks",
        "match_and_pick_from_conveyor",
        "swap_blocks",
        "swap_T",
        "press_by_number",
        "imitate_sorting_sequence",
    ],
    "Open-Vocabulary": [
        "align_blocks",
        "general_pickup",
        "stack_blocks_by_language",
        "solve_equation",
        "classify_objects_by_language",
        "pick_from_conveyor_by_image",
        "store_tools_in_toolbox",
        "pour_by_language",
    ],
}


def average(values):
    return {key: fmean(v[key] for v in values) for key in ("score", "success_rate")}


def score(rows):
    configs = defaultdict(list)
    for row in rows:
        task = (
            row["task_id"]
            .split("/")[-1]
            .removeprefix("robodojo-")
            .replace("-", "_")
            .lower()
        )
        ok = row.get("status") != "error"
        configs[task].append(
            {
                "score": float(row.get("raw_score") or 0) if ok else 0.0,
                "success_rate": 100.0 * bool(ok and row.get("success")),
            }
        )
    dimensions, logical, warnings = {}, {}, []
    short = False
    for dim, names in DIMENSIONS.items():
        tasks = []
        paired = dim == "Generalization"
        limit = 25 if paired else 50
        for name in names:
            keys = [name.lower()]
            if paired:
                keys.append(name.lower() + "_random")
            if not any(k in configs for k in keys):
                continue
            if not all(k in configs for k in keys):
                warnings.append(f"Unpaired Generalization task: {name}")
                continue
            short |= any(len(configs[k]) < limit for k in keys)
            # The adapter reports native points (0–100). Equal variant weights
            # still apply on short runs with unequal numbers of trials.
            variants = [average(configs[k][:limit]) for k in keys]
            logical[name] = average(variants)
            tasks.append(logical[name])
        if tasks:
            dimensions[dim] = average(tasks)
    if len(logical) != 42 or short:
        warnings.append(
            f"Partial coverage: {len(logical)}/42 logical tasks; expect 25+25 or 50 trials"
        )
    return {
        **(
            average(list(dimensions.values()))
            if dimensions
            else {"score": None, "success_rate": None}
        ),
        "by_dimension": dimensions,
        "by_task": logical,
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
