"""Regenerate the hub from the installed upstream LIBERO task order (index 0)."""

import json
from pathlib import Path

from adapter import benchmarks

ROOT = Path(__file__).resolve().parent
SUITES = {"spatial": 10, "object": 10, "goal": 10, "10": 10, "90": 90}


def dataset(folder, name, pattern, tasks):
    folder.mkdir(parents=True, exist_ok=True)
    if folder == ROOT:  # The checked-in manifest owns runtime and scoring defaults.
        return {"name": name, "version": "1.0", "path": ROOT.name, "tasks": tasks}
    (folder / "dataset.toml").write_text(f'''[dataset]
name = "{name}"
version = "1.0"
description = "Official LIBERO interactive tasks ({len(tasks)})"
kind = "world"
tasks = ["{pattern}"]
''')
    return {
        "name": name,
        "version": "1.0",
        "path": folder.relative_to(ROOT.parent).as_posix(),
        "tasks": tasks,
    }


def main():
    available = benchmarks()
    entries, all_tasks = [], []
    for suffix, count in SUITES.items():
        suite = f"libero_{suffix}"
        bench = available[suite]()
        assert bench.n_tasks == count
        tasks = []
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
resources = {{ gpus = 1, vram_gb = 2.0 }}

[metadata.chamber.world]
deps = {{ docker_image = "chamber-libero:1.0" }}
adapter = "../../../adapter.py:make_world"
adapter_kwargs = {{ suite = "{suite}", task_id = {i} }}
observe = {{ cameras = ["agentview", "wrist"] }}
''')
            tasks.append(
                {"name": name, "path": folder.relative_to(ROOT.parent).as_posix()}
            )
        view = ROOT / "suites" / suffix
        entries.append(dataset(view, f"libero-{suffix}", "tasks/*", tasks))
        link = view / "tasks"
        if not link.is_symlink():
            link.symlink_to(f"../../tasks/{suffix}", target_is_directory=True)
        all_tasks.extend(tasks)
    entries.insert(0, dataset(ROOT, "libero", "tasks/*/*", all_tasks))
    registry = ROOT.parent / "registry.json"
    if registry.exists():
        entries.extend(
            e
            for e in json.loads(registry.read_text())
            if e["path"].split("/")[0] != ROOT.name
        )
    registry.write_text(json.dumps(entries, indent=2) + "\n")


if __name__ == "__main__":
    main()
