"""Generate the official benchmark subset without importing Isaac Sim."""

import argparse
import ast
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONTROL_HZ = 15


def inventory(repo):
    source = repo / "robolab"
    constants = ast.parse((source / "constants.py").read_text())
    categories = next(
        ast.literal_eval(node.value)
        for node in constants.body
        if isinstance(node, ast.Assign)
        and getattr(node.targets[0], "id", None) == "BENCHMARK_TASK_CATEGORIES"
    )
    tasks = source / "tasks"
    rows = json.loads((tasks / "_metadata/task_metadata.json").read_text())
    files = set((tasks / "benchmark").glob("*.py"))
    if len(rows) != 120 or {tasks / row["filename"] for row in rows} != files:
        raise ValueError("Expected the complete RoboLab-120 benchmark")
    result = {}
    for row in rows:
        name = row["task_name"]
        module = ast.parse((tasks / row["filename"]).read_text())
        if not any(isinstance(c, ast.ClassDef) and c.name == name for c in module.body):
            raise ValueError(f"Missing class {name}")
        stem = re.sub(r"([a-z0-9])([A-Z])", r"\1-\2", name.removesuffix("Task"))
        slug = "robolab120-" + re.sub(r"([A-Z])([A-Z][a-z])", r"\1-\2", stem).lower()
        if slug in result:
            raise ValueError(f"Duplicate slug {slug}")
        attrs = row["attributes"].split(", ") if row["attributes"] else []
        axes = sorted({categories[a] for a in attrs if a in categories})
        tags = [row["difficulty_label"], *axes, *attrs]
        result[slug] = (row, tags)
    return result


def generate(repo):
    entries = []
    for slug, (row, tags) in sorted(inventory(repo).items()):
        folder = ROOT / "tasks" / slug
        folder.mkdir(parents=True, exist_ok=True)
        instruction = row["instruction_variants"]["default"].strip()
        (folder / "instruction.md").write_text(instruction + "\n")
        (folder / "task.toml").write_text(f"""schema_version = "1.1"

[task]
name = "robolab120/{slug}"
description = {json.dumps(instruction)}

[metadata.chamber]
format = "chamber/0.4"
kind = "world"
tags = {json.dumps(tags)}
resources = {{ gpus = 1, vram_gb = 12.0 }}

[metadata.chamber.world]
adapter = "../../adapter.py:make_world"
adapter_kwargs = {{ task_id = "{row["task_name"]}" }}
observe = {{ cameras = ["over_shoulder_left_camera", "wrist_cam"] }}
max_steps = {int(row["episode_s"]) * CONTROL_HZ}
""")
        entries.append({"name": slug, "path": f"robolab120/tasks/{slug}"})
    return {
        "name": "robolab120",
        "version": "0.3.3",
        "path": "robolab120",
        "tasks": entries,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Pinned NVlabs/RoboLab checkout")
    print(json.dumps(generate(parser.parse_args().repo), indent=2))
