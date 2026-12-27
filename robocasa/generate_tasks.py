"""Run with RoboCasa v1.0 installed. --registry emits a standalone JSON entry."""

import argparse
import contextlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ALIASES = {
    "ManipulateDrawer": "OpenDrawer",
    "ManipulateSinkFaucet": "TurnOnSinkFaucet",
    "ManipulateStoveKnob": "TurnOnStove",
    "MicrowavePressButton": "TurnOnMicrowave",
    "PickPlaceCoffee": "CoffeeServeMug",
}
BASES = {"Kitchen", "ManipulateLowerDoor", "OpenDropDownDoor", "CloseDropDownDoor"}


def registry():
    tasks = [
        {"name": p.parent.name, "path": p.parent.relative_to(ROOT.parent).as_posix()}
        for p in sorted((ROOT / "tasks").glob("*/task.toml"))
    ]
    return {"name": "robocasa", "version": "1.0", "path": "robocasa", "tasks": tasks}


def generate():
    from robocasa.environments.kitchen.kitchen import REGISTERED_KITCHEN_ENVS
    from robocasa.utils.dataset_registry import (
        ATOMIC_TASK_DATASETS,
        COMPOSITE_TASK_DATASETS,
        TARGET_TASKS,
    )

    import robocasa

    assert robocasa.__version__ in ("1.0.0", "1.0.1")
    splits = {env: split for split, tasks in TARGET_TASKS.items() for env in tasks}
    assert len(splits) == 50
    limits = ATOMIC_TASK_DATASETS | COMPOSITE_TASK_DATASETS
    counts = {"atomic": 0, "composite": 0}
    for env in sorted(REGISTERED_KITCHEN_ENVS.keys() - BASES):
        cls = REGISTERED_KITCHEN_ENVS[env]
        group = cls.__module__.split(".")[3]
        counts[group] += 1
        horizon = limits.get(env, {}).get("horizon", 1000)
        tags = [group]
        if env in splits:
            tags += ["leaderboard_50", splits[env]]
            if robocasa.__version__ == "1.0.0":
                horizon = horizon * 3 // 2
        elif robocasa.__version__ == "1.0.1" and env in limits:
            horizon = horizon * 2 // 3
        name = "robocasa-" + env.lower()
        alias = (
            f'alias_of = "robocasa/robocasa-{ALIASES[env].lower()}"\n'
            if env in ALIASES
            else ""
        )
        classification = alias or f"tags = {json.dumps(tags)}\n"
        folder = ROOT / "tasks" / name
        folder.mkdir(parents=True, exist_ok=True)
        instruction = f"Complete {env} in the kitchen. Follow the episode instruction returned at reset."
        (folder / "instruction.md").write_text(instruction + "\n")
        (folder / "task.toml").write_text(f"""schema_version = "1.1"

[task]
name = "robocasa/{name}"
description = "{instruction}"

[metadata.chamber]
format = "chamber/0.4"
kind = "world"
{classification}resources = {{ gpus = 1, vram_gb = 4.0 }}

[metadata.chamber.world]
deps = {{ docker_image = "chamber-robocasa:1.0" }}
adapter = "../../adapter.py:make_world"
adapter_kwargs = {{ env_name = "{env}" }}
observe = {{ cameras = ["left", "right", "wrist"] }}
max_steps = {horizon}
""")
    assert counts == {"atomic": 70, "composite": 300}, counts
    assert len(registry()["tasks"]) == sum(counts.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", action="store_true")
    if parser.parse_args().registry:
        print(json.dumps(registry(), indent=2))
    else:
        with contextlib.redirect_stdout(sys.stderr):
            generate()
