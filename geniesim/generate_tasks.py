"""Regenerate the published catalog's episode counts and native horizons."""

import argparse
import json
import os
from pathlib import Path

import yaml

TASKS = Path(__file__).resolve().parent / "tasks"


def horizon(action):
    """Sequential stages add. A surrounding race against StepOut caps its subtree."""
    ((kind, children),) = action.items()
    if kind == "ActionList":
        return sum(horizon(child) for child in children)
    if kind in ("ActionSetWaitAny", "ActionSetSuccessFirst"):
        (limit,) = [child["StepOut"] for child in children if "StepOut" in child]
        if type(limit) is int and limit > 0:
            return limit
    raise ValueError(f"Unknown or unbounded native action: {action}")


def task_config(root, name):
    config = yaml.safe_load((root / "config" / f"{name}.yaml").read_text())
    bench = config["benchmark"]
    backend = config.get("runtime", bench.get("backend", "isaac"))
    kwargs = f'config_name = "{name}"'
    if backend == "isaac":
        folder = root / "benchmark/config"
        task = json.loads(
            (folder / "eval_tasks" / f"{bench['task_name']}.json").read_text()
        )
        robot = Path(task["robot"]["robot_cfg"]).stem
        layouts = folder / "llm_task" / bench["sub_task_name"]
        limits = []
        for layout in layouts.iterdir():
            if not layout.name.isdigit():
                continue
            problems = json.loads((layout / "problems.json").read_text())
            for problem in problems.values():
                selected = problem.get("ScoringByRobot", {}).get(robot, problem)
                (tree,) = selected["Acts"]
                limits.append(horizon(tree))
        count, steps = len(limits), max(limits)
    else:
        count = bench["num_instances"]
        kwargs += f', backend = "{backend}"'
        if backend == "mujoco":
            rubik = config["rubik"]
            steps = int(rubik["timeout_seconds"] * rubik["control_hz"])
        elif backend == "libuipc":
            steps = config["libuipc"]["max_steps"]
        elif backend == "newton":
            steps = config["max_steps"]
        else:
            raise ValueError(f"Unknown backend: {backend}")
    return f"""schema_version = "1.1"

[task]
name = "geniesim/{name}"
description = "{name.split("_", 2)[2].replace("_", " ")}"

[metadata.chamber]
episode_space = {{ kind = "finite", count = {count}, wrap_seed = true }}

[metadata.chamber.world]
max_steps = {steps}
adapter_kwargs = {{ {kwargs} }}
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source = Path(os.environ["CHAMBER_ASSET_GENIESIM_SOURCE"])
    root = source / "source/geniesim_benchmark/src/geniesim_benchmark"
    for path in sorted(TASKS.glob("*/task.toml")):
        content = task_config(root, path.parent.name)
        if args.check:
            if path.read_text() != content:
                raise SystemExit(f"Stale task: {path}")
        else:
            path.write_text(content)
