"""Regenerate the Chamber inventory with the pinned RUABench Python environment."""

import json
import math
from pathlib import Path

from ruabench.env.camera import CameraUtils
from ruabench.runner import resolve_episode
from ruabench.runner.cli import task_instruction
from ruabench.task.registry import TASK_CATALOGUE, source_task_id

ROOT = Path(__file__).resolve().parent
MARKER = "<!-- generated task inventory -->"


def main():
    entries = []
    rows = [
        "| # | Official ID | Configuration | Scene | Robot | Steps |",
        "|---|---|---|---|---|---:|",
    ]
    for item in TASK_CATALOGUE:
        task_id = item["task_id"]
        name = Path(item["config"]).parent.name
        slug = "ruabench-" + name.replace("_", "-")
        instruction = task_instruction(task_id)
        episode = resolve_episode(task_id, difficulty="offline")
        env = episode.environment
        cameras = ["external", *CameraUtils.wrist_views(env.camera)]
        limit = math.ceil(
            episode.run.max_env_steps
            * episode.run.control_hz
            / env.simulation.physics_hz
        )
        robot = " + ".join(arm.name for arm in env.robot.arms.values())
        rows.append(
            f"| {item['number']:02d} | {task_id} | [{name}](tasks/{slug}) | "
            f"{env.scene.kind} | {robot} | {limit} |"
        )
        folder = ROOT / "tasks" / slug
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "instruction.md").write_text(instruction + "\n", encoding="utf-8")
        (folder / "task.toml").write_text(
            f"""schema_version = "1.1"

[task]
name = "ruabench/{slug}"
description = {json.dumps(instruction)}

[metadata.chamber]
format = "chamber/0.4"
kind = "world"
resources = {{ gpus = 1, vram_gb = 16.0 }}

[metadata.chamber.world]
deps = {{ docker_image = "chamber-ruabench:0.2.0" }}
adapter = "../../adapter.py:make_world"
adapter_kwargs = {{ task_id = "{task_id}", mode = "offline" }}
observe = {{ cameras = {json.dumps(cameras)} }}
max_steps = {limit}
""",
            encoding="utf-8",
        )
        entries.append({"name": slug, "path": f"ruabench/tasks/{slug}"})
    assert len({e["name"] for e in entries}) == len(entries) == 73
    assert len({source_task_id(x["task_id"]) for x in TASK_CATALOGUE}) == 65
    readme = ROOT / "README.md"
    intro = readme.read_text(encoding="utf-8").split(MARKER)[0].rstrip()
    readme.write_text("\n".join([intro, "", MARKER, "", *rows, ""]), encoding="utf-8")
    print(
        json.dumps(
            {
                "name": "ruabench",
                "version": "0.2.0",
                "path": "ruabench",
                "tasks": entries,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
