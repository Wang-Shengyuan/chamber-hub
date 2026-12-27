"""RoboDojo 2424484 scripts/internal/summarize_result.py, with partial diagnostics."""

import argparse
import json
import tomllib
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


def _layout_id(row, key):
    """Check both the journal and the original reset receipt before deduplication."""
    values = set()
    for source in (row, row.get("reset_info") or {}):
        value = source.get(key)
        if value is None:
            continue
        if isinstance(value, str) and value.isdecimal():
            value = int(value)
        if type(value) is not int or value < 0:
            raise ValueError(f"{row['task_id']}: invalid {key} {value!r}")
        values.add(value)
    if len(values) > 1:
        raise ValueError(f"{row['task_id']}: conflicting {key} values")
    return next(iter(values), None)


def _trial(row, layout_count):
    seed = row.get("requested_seed")
    if seed is None:
        seed = row.get("seed")
    # layout is the original bank ID. layout_index counts only valid layouts.
    physical = _layout_id(row, "layout")
    layout = _layout_id(row, "layout_index")
    if layout is None:
        # A legacy bank ID is only unambiguous when it agrees with the plan.
        # Missing/failed resets may have only a planned seed.
        if physical is not None and (
            seed is None or physical != int(seed) % layout_count
        ):
            raise ValueError(
                f"{row['task_id']}: ambiguous layout {physical}, missing layout_index"
            )
        if seed is None:
            raise ValueError(f"{row['task_id']}: missing layout and requested seed")
        layout = int(seed) % layout_count
    group = row.get("group_index")
    status = row.get("status", "ok")
    missing = status == "missing" or row.get("error") == "missing episode"
    ok = status == "ok" and not missing
    success = ok and bool(row.get("success"))
    points = float(row.get("raw_score") or 0) if ok and not success else 0.0
    # Sort by the planned identity. For identical keys, keep the conservative
    # result so a conflicting duplicate cannot improve the score by arriving first.
    return (
        layout,
        int(seed) if seed is not None else layout,
        int(group) if group is not None else -1,
        not missing,
        100.0 if success else points,
        100.0 * success,
        int(physical) if physical is not None else -1,
    )


def _variant(name, rows, limit):
    slug = "robodojo-" + name.lower().replace("_", "-")
    path = Path(__file__).parent / "tasks" / slug / "task.toml"
    meta = tomllib.loads(path.read_text())["metadata"]["chamber"]
    count = meta["episode_space"]["count"]
    if count != limit:
        raise ValueError(f"{name}: expected {limit} official layouts, got {count}")
    bank_ids, slot_ids = {}, {}
    slots, duplicates = {}, set()
    missing = set(range(limit))
    for layout, _, _, recorded, points, success, physical in sorted(
        _trial(r, count) for r in rows
    ):
        if physical >= 0 and bank_ids.setdefault(physical, layout) != layout:
            raise ValueError(f"{name}: layout {physical} assigned to multiple slots")
        if physical >= 0 and slot_ids.setdefault(layout, physical) != physical:
            raise ValueError(f"{name}: slot {layout} assigned to multiple layouts")
        if layout in slots:
            duplicates.add(layout)
            continue
        slots[layout] = {"score": points, "success_rate": success}
        if recorded:
            missing.discard(layout)

    # Preserve short prefix runs. Gaps inside the prefix count as zero, and no
    # layout beyond the official window can fill a missing or failed slot.
    window = range(min(limit, max(slots) + 1))
    zero = {"score": 0.0, "success_rate": 0.0}
    return average([slots.get(i, zero) for i in window]), {
        "excess": sorted(i for i in slots if i >= limit),
        "duplicates": sorted(duplicates),
        "missing": sorted(missing),
    }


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
        configs[task].append(row)
    dimensions, logical, warnings = {}, {}, []
    diagnostics = {}
    short = False
    for dim, names in DIMENSIONS.items():
        tasks = []
        paired = dim == "Generalization"
        limit = 25 if paired else 50
        for name in names:
            keys = [name]
            if paired:
                keys.append(name + "_random")
            variants = []
            for key in keys:
                if key.lower() in configs:
                    result, diagnostics[key] = _variant(
                        key, configs[key.lower()], limit
                    )
                    variants.append(result)
                    short |= bool(diagnostics[key]["missing"])
            if not variants:
                continue
            if len(variants) != len(keys):
                warnings.append(f"Unpaired Generalization task: {name}")
                continue
            # The adapter reports native points (0–100). Equal variant weights
            # still apply on short runs with unequal numbers of trials.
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
        "layout_diagnostics": diagnostics,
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
