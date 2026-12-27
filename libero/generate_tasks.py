"""Regenerate LIBERO tasks and suites. Then run `chamber datasets registry` at Hub root."""

import json
from pathlib import Path

from adapter import benchmarks

ROOT = Path(__file__).resolve().parent
SUITES = {"spatial": 10, "object": 10, "goal": 10, "10": 10, "90": 90}
# Step limits of the OpenVLA LIBERO evaluation, also used by libero-pro.
LIMITS = {"spatial": 220, "object": 280, "goal": 300, "10": 520, "90": 400}


def write_suite(folder, suffix, count):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "dataset.toml").write_text(f"""[dataset]
name = "libero-{suffix}"
version = "1.0"
description = "Official LIBERO interactive tasks ({count})"
kind = "world"
tasks = ["tasks/*"]
""")


def main():
    available = benchmarks()
    for suffix, count in SUITES.items():
        suite = f"libero_{suffix}"
        tags = [suite] if suffix == "90" else [suite, "leaderboard_40"]
        bench = available[suite]()
        assert bench.n_tasks == count
        for i in range(count):
            task = bench.get_task(i)
            assert len(bench.get_task_init_states(i)) == 50
            assert Path(bench.get_task_bddl_file_path(i)).is_file()
            name = f"libero-{suffix}-{i}"
            folder = ROOT / "tasks" / suffix / name
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "instruction.md").write_text(task.language + "\n")
            (folder / "task.toml").write_text(f'''schema_version = "1.1"

[task]
name = "libero/{name}"
description = {json.dumps(task.language)}

[metadata.chamber]
format = "chamber/0.4"
kind = "world"
tags = {json.dumps(tags)}
resources = {{ gpus = 1, vram_gb = 2.0 }}

[metadata.chamber.world]
max_steps = {LIMITS[suffix]}
deps = {{ docker_image = "chamber-libero:1.0" }}
adapter = "../../../adapter.py:make_world"
adapter_kwargs = {{ suite = "{suite}", task_id = {i} }}
observe = {{ cameras = ["agentview", "wrist"] }}
''')
        view = ROOT / "suites" / suffix
        write_suite(view, suffix, count)
        link = view / "tasks"
        if not link.is_symlink():
            link.symlink_to(f"../../tasks/{suffix}", target_is_directory=True)


if __name__ == "__main__":
    main()
