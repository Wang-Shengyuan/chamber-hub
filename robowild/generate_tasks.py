"""Read the pinned upstream definitions without importing Isaac Sim."""

import argparse
import csv
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
HEAD = ["head_cam", "wrist_cam_left", "wrist_cam_right"]
CAMERAS = {
    "Dexmate": HEAD,
    "Aloha": ["mid_cam", "wrist_cam_fl", "wrist_cam_fr"],
    "franka_mobile": ["left_cam", "right_cam", "wrist_cam"],
    "G1Dex3": HEAD,
}


def inventory(repo):
    base = repo / "source/robowild/robowild/tasks/robowild"
    configs = {
        p.parent.name: yaml.safe_load(p.read_text(encoding="utf-8"))
        for p in sorted(base.glob("*/config.yaml"))
    }
    with (repo / "cross_embodiment_tasks.csv").open(
        encoding="utf-8", newline=""
    ) as src:
        cross = [row["Task"] for row in csv.DictReader(src)]
    scenes = {cfg["scene"] for cfg in configs.values()}
    if (len(configs), len(scenes), len(cross), len(set(cross))) != (239, 38, 34, 34):
        raise ValueError("Unexpected RoboWild release inventory")
    if not set(cross) <= configs.keys():
        raise ValueError("Unknown task in cross_embodiment_tasks.csv")
    for task, cfg in configs.items():
        if (
            not (base / task / "evaluator.py").is_file()
            or cfg["robots"]["default"] != "Dexmate"
        ):
            raise ValueError(f"Missing evaluator or unexpected default for {task}")
        for robot in CAMERAS:
            if robot != "Dexmate" and task not in cross:
                continue
            profile = cfg["robots"]["profiles"][robot]
            if profile["control_mode"] != ("bfm" if robot == "G1Dex3" else "ik"):
                raise ValueError(f"Unexpected controller for {task} {robot}")
            yield task, robot, cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="RoboWild checkout")
    entries = []
    for task, robot, cfg in list(inventory(parser.parse_args().repo)):
        slug = f"robowild-{robot.lower().replace('_', '-')}-{task}"
        folder = ROOT / "tasks" / slug
        folder.mkdir(parents=True, exist_ok=True)
        instruction = cfg["instruction"].strip()
        limit = cfg["robot_api_call_limit"]
        (folder / "instruction.md").write_text(instruction + "\n", encoding="utf-8")
        (folder / "task.toml").write_text(
            f"""schema_version = "1.1"

[task]
name = "robowild/{slug}"
description = {json.dumps(instruction)}

[metadata.chamber]
format = "chamber/0.4"
kind = "world"
resources = {{ gpus = 1, vram_gb = 24.0 }}

[metadata.chamber.world]
deps = {{ docker_image = "chamber-robowild:1.0" }}
adapter = "../../adapter.py:make_world"
adapter_kwargs = {{ task_id = "{task}", robot_type = "{robot}", max_steps = {limit} }}
observe = {{ cameras = {json.dumps(CAMERAS[robot])} }}
max_steps = {limit}
""",
            encoding="utf-8",
        )
        entries.append({"name": slug, "path": f"robowild/tasks/{slug}"})
    print(
        json.dumps(
            {
                "name": "robowild",
                "version": "1.0",
                "path": "robowild",
                "tasks": entries,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
