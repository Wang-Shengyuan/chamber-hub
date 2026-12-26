"""Materialize the InstructMove evaluation variants, one seed bank per variant."""

import json
from pathlib import Path

TASKS = (
    ("pick_category", "piperx", "seen"),
    ("pick_category", "piperx", "unseen_instance"),
    ("pick_category", "piperx", "unseen_category"),
    ("pick_attribute", "piperx", "unseen_instance"),
    ("spatial_pick", "franka", "seen"),
    ("spatial_pick", "franka", "ood"),
    ("spatial_pick", "franka", "legacy"),
    ("place_a2b", "piperx", "unseen_instance"),
    ("place_a2b", "franka", "unseen_instance"),
)

DESCRIPTIONS = {
    "pick_category": "Lift the object named in the instruction.",
    "pick_attribute": "Lift the object with the requested color.",
    "spatial_pick": "Lift the object identified by its relation to the reference object.",
    "place_a2b": "Pick the specified object and place it in the requested receptacle.",
}


def manifests():
    for task, robot, split in TASKS:
        name = f"instructmove-{task}-{robot}-{split}".replace("_", "-")
        cameras = (
            ["static_camera", "left_hand_camera", "right_hand_camera"]
            if robot == "piperx"
            else ["ext1_camera", "ext2_camera", "wrist_camera"]
        )
        text = f'''schema_version = "1.1"

[task]
name = "instructmove/{name}"
description = "{DESCRIPTIONS[task]}"

[metadata.chamber]
format = "chamber/0.4"
kind = "world"
tags = {json.dumps([task, robot, split])}
episode_space = {{ kind = "finite", count = 100 }}
resources = {{ gpus = 1, vram_gb = 16.0 }}

[metadata.chamber.world]
deps = {{ docker_image = "chamber-instructmove:1.0" }}
adapter = "../../adapter.py:make_world"
adapter_kwargs = {{ task = "{task}", robot = "{robot}", split = "{split}" }}
observe = {{ cameras = {json.dumps(cameras)} }}
max_steps = 300
'''
        yield name, text


if __name__ == "__main__":
    for name, text in manifests():
        folder = Path(__file__).parent / "tasks" / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "task.toml").write_text(text)
