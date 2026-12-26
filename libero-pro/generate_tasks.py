"""Regenerate task descriptions from the pinned BDDL and initialization archives."""

import itertools
import json
import re
import runpy
from pathlib import Path

from adapter import (
    CASES,
    GENERATED_COUNT,
    SUFFIXES,
    files,
    load_states,
    perturb,
    upstream,
)

ROOT = Path(__file__).resolve().parent
LIMITS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}
AXES = ("swap", "environment", "object", "language")


def variants(suite):
    for case in CASES:
        yield case, "", ["robustness", case]
    for axis, suffix in SUFFIXES.items():
        yield axis, suffix, ["single", axis]
    yield "environment", "env", ["single", "environment"]
    for n in range(2, 5):
        for combo in itertools.combinations(AXES, n):
            yield "+".join(combo), "temp", ["combined", *combo]
    if suite == "libero_object":
        for axis in "xy":
            for level in range(1, 6):
                offset = f"{axis}0.{level}"
                yield offset, "temp", ["position", offset]


def instruction(content):
    match = re.search(r"\(:language\s+([^)]*)\)", content)
    if not match or not match[1].strip():
        raise ValueError("Missing BDDL instruction")
    return " ".join(match[1].split())


def main():
    root = upstream() / "libero" / "libero"
    tasks = runpy.run_path(str(root / "benchmark/libero_suite_task_map.py"))[
        "libero_task_map"
    ]
    for suite, limit in LIMITS.items():
        for variant, suffix, tags in variants(suite):
            names = tasks[f"{suite}_{suffix}" if suffix else suite]
            assert len(set(names)) == len(names) == 10
            for i, task in enumerate(names):
                bddl, archive = files(root, suite, variant, task)
                if archive:
                    count = len(load_states(archive))
                    if not count:
                        if (
                            variant == "y0.5"
                            and task
                            == "pick_up_the_cream_cheese_and_place_it_in_the_basket"
                        ):
                            continue
                        raise ValueError(f"Empty archive: {archive}")
                    content = bddl.read_text()
                else:
                    count = GENERATED_COUNT
                    content = perturb(bddl, suite, variant)
                language = instruction(content)
                slug = variant.replace("+", "-").replace(".", "").replace("_", "-")
                name = f"{suite.removeprefix('libero_')}-{slug}-{i}"
                folder = ROOT / "tasks" / suite / name
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "instruction.md").write_text(language + "\n")
                (folder / "task.toml").write_text(f'''schema_version = "1.1"

[task]
name = "libero-pro/{name}"
description = {json.dumps(language)}

[metadata.chamber]
format = "chamber/0.4"
kind = "world"
tags = {json.dumps([suite, *tags])}
resources = {{ gpus = 1, vram_gb = 2.0 }}
episode_space = {{ kind = "finite", count = {count} }}

[metadata.chamber.world]
max_steps = {limit}
adapter = "../../../adapter.py:make_world"
adapter_kwargs = {{ suite = "{suite}", variant = "{variant}", task = "{task}" }}
observe = {{ cameras = ["agentview", "wrist"] }}
''')


if __name__ == "__main__":
    main()
