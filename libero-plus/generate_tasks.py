"""Check the complete upstream inventory and emit only the 28 Hub tasks."""

from pathlib import Path

from adapter import AXES, suite_tasks

ROOT = Path(__file__).resolve().parent
# Suite -> step limit of the OpenVLA LIBERO evaluation, also used by libero-pro.
SUITES = {"spatial": 220, "object": 280, "goal": 300, "10": 520}


def validate(benchmark, groups):
    for rows in groups.values():
        for row in rows:
            index = row["id"] - 1
            virtual = Path(benchmark.get_task_bddl_file_path(index))
            physical = virtual.with_name(virtual.stem.split("_view_")[0] + ".bddl")
            if not physical.is_file():
                raise FileNotFoundError(physical)
            # The official one-trial protocol selects state zero. Let Plus
            # resolve the shared state banks and new-object exceptions.
            if not len(benchmark.get_task_init_states(index)[0]):
                raise ValueError(f"Missing initial state for {virtual}")


def write_task(suffix, axis, count):
    name = f"libero-plus-{suffix}-{axis}"
    folder = ROOT / "tasks" / suffix / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "instruction.md").write_text(
        "Follow the manipulation instruction returned by the environment at reset.\n"
    )
    (folder / "task.toml").write_text(f'''schema_version = "1.1"

[task]
name = "libero-plus/{name}"
description = "LIBERO-Plus {suffix} / {AXES[axis]}"

[metadata.chamber]
format = "chamber/0.4"
kind = "world"
tags = ["libero_{suffix}", "{axis}"]
episode_space = {{ kind = "finite", count = {count} }}
resources = {{ gpus = 1, vram_gb = 2.0 }}

[metadata.chamber.world]
max_steps = {SUITES[suffix]}
adapter = "../../../adapter.py:make_world"
adapter_kwargs = {{ suite = "libero_{suffix}", axis = "{axis}" }}
observe = {{ cameras = ["agentview", "wrist"] }}
''')


def main():
    counts = {}
    for suffix in SUITES:
        benchmark, groups = suite_tasks(f"libero_{suffix}")
        validate(benchmark, groups)
        for axis in AXES:
            counts[suffix, axis] = len(groups[axis])
    if sum(counts.values()) != 10030 or not all(counts.values()):
        raise ValueError(f"Unexpected LIBERO-Plus inventory: {counts}")
    for (suffix, axis), count in counts.items():
        write_task(suffix, axis, count)
    print(f"{len(counts)} tasks, {sum(counts.values())} verified variants")


if __name__ == "__main__":
    main()
