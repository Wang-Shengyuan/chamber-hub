"""Generate Mini World tasks from the official v1.0.7 E2E control budgets."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = {
    "M1": ("Track the workpiece and reproduce its route.", (1712, 1977, 2450)),
    "M2": ("Remember and match the cards.", (1143, 2125, 4578)),
    "DR1": (
        "Pick packages from the conveyor into the collection tray.",
        (807, 998, 1465),
    ),
    "PR1": ("Adjust the linear resistor to the requested resistance.", (188, 188, 188)),
    "CP02": ("Reproduce the decorations on the rotating cake.", (4034, 3146, 4179)),
    "CP05": ("Reproduce the demonstrated keyboard sequence.", (1948, 2294, 3283)),
    "CP06": ("Weigh the produce and balance the scale.", (1032, 1501, 1731)),
    "CP10": ("Return the incoming balls while avoiding red balls.", (1880, 2384, 2737)),
}


def inventory():
    for task, (description, limits) in sorted(TASKS.items()):
        for level, limit in zip(("easy", "medium", "hard"), limits):
            yield (
                task,
                level,
                limit,
                description + " Follow the episode instruction at reset.",
            )


def main():
    entries = []
    for task, level, limit, instruction in inventory():
        slug = "mind2act-" + task.lower() + "-" + level
        folder = ROOT / "tasks" / slug
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "instruction.md").write_text(instruction + "\n", encoding="utf-8")
        (folder / "task.toml").write_text(
            f"""schema_version = "1.1"

[task]
name = "mind2act/{slug}"
description = {json.dumps(instruction)}

[metadata.chamber]
format = "chamber/0.4"
kind = "world"
episode_space = {{ kind = "finite", count = 30 }}
reward_spec = {{ raw_min = 0, raw_max = 100, normalized = true, binary_success = false }}
resources = {{ gpus = 1, vram_gb = 12.0 }}

[metadata.chamber.world]
deps = {{ docker_image = "chamber-mind2act:1.0" }}
adapter = "../../adapter.py:make_world"
adapter_kwargs = {{ task_name = "{task}", difficulty = "{level}" }}
observe = {{ cameras = ["cam_head", "cam_left_wrist", "cam_right_wrist"] }}
max_steps = {limit}
""",
            encoding="utf-8",
        )
        entries.append({"name": slug, "path": f"mind2act/tasks/{slug}"})
    (ROOT / "dataset.toml").write_text(
        f"""[dataset]
name = "mind2act"
version = "1.0"
description = "Mind2Act Mini World task and difficulty combinations ({len(entries)})"
kind = "world"
tasks = ["tasks/*"]
""",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "name": "mind2act",
                "version": "1.0",
                "path": "mind2act",
                "tasks": entries,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
