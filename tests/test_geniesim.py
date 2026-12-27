"""Offline checks for the published Genie Sim suite and Wuji wire contract."""

import json
import os
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest
from chamber.registry import build_registry
from chamber.rollout.action_spec import ActionSpec
from chamber.rollout.adapters import load_adapter
from chamber.rollout.adapters.task import native_world_config
from chamber.spec.dataset import load_dataset
from chamber.spec.resolve import resolve_task

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "geniesim"
WUJI = {
    "cloth_hanger": ("libuipc", "Cloth", 2400),
    "drawstring_bag": ("libuipc", "Cloth", 2400),
    "fold_cloth": ("libuipc", "Cloth", 2400),
    "wok_flip": ("newton", "Wok", 600),
    "rubik_cube_solve": ("mujoco", "Cube", 1800),
}


def test_geniesim_catalog():
    tasks = load_dataset(SUITE / "dataset.toml").task_dirs()
    assert len(tasks) == 136
    assert sum(p.name.startswith("g1op_s2r_") for p in tasks) == 8
    episodes = 0
    for path in tasks:
        task = resolve_task(path)
        assert task.source.data["task"]["name"] == "geniesim/" + path.name
        assert task.meta.episode_space.kind == "finite"
        episodes += task.meta.episode_space.count
        config = native_world_config(task)
        file, entry = config["adapter"].split(":")
        assert (path / file).resolve() == SUITE / "adapter.py"
        assert entry == "make_world"
        assert config["cameras"] == ["head", "left_hand", "right_hand"]
        assert config["warm_reset"]
        kwargs = {"config_name": path.name}
        suffix = path.name.removeprefix("g2crsbwuji_dexmanip_")
        if suffix in WUJI:
            engine, _, steps = WUJI[suffix]
            kwargs["backend"] = engine
            assert config["max_steps"] == steps
            assert task.meta.episode_space.count == 10
        assert config["adapter_kwargs"] == kwargs
    assert episodes == 6652


def test_hub_registry_is_current():
    assert json.loads((ROOT / "registry.json").read_text()) == build_registry(ROOT)


def test_native_stage_horizons():
    horizon = runpy.run_path(str(SUITE / "generate_tasks.py"))["horizon"]

    def stage(n):
        return {"ActionSetWaitAny": [{"Pick": "obj"}, {"StepOut": n}]}

    sequence = {"ActionList": [stage(900), stage(1200), stage(4800)]}
    assert horizon(sequence) == 6900
    assert horizon({"ActionSetWaitAny": [sequence, {"StepOut": 6000}]}) == 6000
    for name, expected in {
        "g2op_if_pick_block_color": 400,
        "g2op_spatial_stack_bowls": 1500,
        "g2crsbwuji_dexmanip_stack_bowls": 2400,
        "g2crsb90d_wbc_clean_the_blackboard": 6000,
        "g2crsb90d_wbc_transport_cartons_to_table": 15600,
    }.items():
        assert native_world_config(SUITE / "tasks" / name)["max_steps"] == expected


@pytest.mark.parametrize("task", WUJI)
def test_wuji_dispatch(task, monkeypatch, tmp_path):
    # Construct through Chamber's sparse-checkout loader. SDK imports wait for reset.
    monkeypatch.setenv("CHAMBER_ASSET_GENIESIM_SOURCE", str(tmp_path / "source"))
    monkeypatch.setenv("CHAMBER_ASSET_GENIESIM_ASSETS", str(tmp_path / "assets"))
    monkeypatch.delenv("CHAMBER_ASSET_GENIESIM_KIT_CACHE", raising=False)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(os, "environ", os.environ.copy())
    path = SUITE / "tasks" / ("g2crsbwuji_dexmanip_" + task)
    config = native_world_config(path)
    world = load_adapter(
        config["adapter"], task_dir=path, root=SUITE, kwargs=config["adapter_kwargs"]
    )
    try:
        assert world.engine.__name__ == WUJI[task][1]
        assert world.config.stem == path.name
        spec = ActionSpec.from_info(world.action_space_info())
        assert spec.dim == 54
        assert [(f.name, f.size) for f in spec.fields] == [
            ("left_arm", 7),
            ("left_gripper", 20),
            ("right_arm", 7),
            ("right_gripper", 20),
        ]
        for rows in ([], [[0] * 53], [[0] * 54, [np.nan] * 54]):
            with pytest.raises(ValueError, match="54 finite"):
                world.step_chunk(rows)
    finally:
        world.close()


def test_wuji_joint_order_and_camera_basis(monkeypatch):
    monkeypatch.syspath_prepend(str(SUITE))
    from wuji import CHAMBER_ORDER, NATIVE_ORDER
    from wuji_render import _camera_pose

    row = np.arange(54)
    native = row[NATIVE_ORDER]
    np.testing.assert_array_equal(native, np.r_[0:7, 27:34, 7:27, 34:54])
    np.testing.assert_array_equal(native[CHAMBER_ORDER], row)
    pose = _camera_pose({"eye": [1, 2, 3], "forward": [0, 0, 2], "up": [0, -1, 0.1]})
    np.testing.assert_allclose(pose[:3, :3], np.eye(3))
    np.testing.assert_allclose(pose[:3, 3], [1, 2, 3])


def test_wuji_reuses_kit_but_releases_each_episode(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SUITE))
    monkeypatch.setattr(os, "environ", os.environ.copy())
    import wuji

    events = []

    class Kit:
        def __init__(self):
            events.append("start")

        def close(self):
            events.append("stop")

    class Solver:
        def reset(self, config, index, directory, assets, ros):
            self.directory = directory
            events.append(index)

        def close(self):
            assert self.directory.is_dir()
            events.append("solver")

    class Renderer:
        def __init__(self, app):
            assert isinstance(app, Kit)

        def close(self):
            events.append("stage")

    monkeypatch.setattr(wuji, "start_kit", Kit)
    monkeypatch.setattr(wuji, "Renderer", Renderer)
    monkeypatch.setitem(wuji.ENGINES, "libuipc", Solver)
    world = wuji.WujiWorld("test", "libuipc", tmp_path, tmp_path)
    monkeypatch.setattr(world, "_observe", lambda: world.sim.directory)
    first = world.reset(0)
    second = world.reset(1)
    assert not first.exists() and second.exists()
    world.close()
    assert not second.exists()
    assert events == ["start", 0, "stage", "solver", 1, "stage", "solver", "stop"]
