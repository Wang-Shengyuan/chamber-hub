"""CPU contract tests. No Kit, asset checkout or policy server required."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from chamber.rollout.harnesses.open_rua import _Controller

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


adapter = _load("adapter")


def test_inventory():
    generated = dict(_load("generate_tasks").manifests())
    checked_in = {p.parent.name: p.read_text() for p in ROOT.glob("tasks/*/task.toml")}
    assert len(generated) == 9
    assert generated == checked_in


def test_resampling_keeps_100_distinct_episodes():
    seeds = [adapter._scene_seed("pick_attribute", i) for i in range(100)]
    assert seeds == [seed for seed in range(100000, 100101) if seed != 100049]
    assert adapter._scene_seed("pick_category", 49) == 100049


def test_calibration_and_refresh():
    data = SimpleNamespace(
        output={
            "rgb": np.zeros((1, 2, 3, 4), np.uint8),
            "depth": np.array([[[1.25, -1, np.nan], [np.inf, 0, 0.4]]]),
        },
        intrinsic_matrices=np.array([[[2, 0, 1], [0, 2, 1], [0, 0, 1]]]),
        pos_w=np.array([[4, 5, 6]]),
        quat_w_ros=np.array([[0.5, 0.5, 0.5, 0.5]]),
    )
    world = adapter.InstructMoveWorld.__new__(adapter.InstructMoveWorld)
    world.sensors = {"eye": SimpleNamespace(data=data, update=Mock())}
    world.origin = np.array([3, 3, 3])
    world.env = Mock()
    world.snapshot = None
    snap = world.render_snapshot()
    meta = snap["cameras_meta"]["eye"]
    depth = snap["depths"]["eye"]
    assert (meta["height"], meta["width"]) == depth.shape == (2, 3)
    assert depth.dtype == np.float32
    np.testing.assert_allclose(depth, [[1.25, 0, 0], [0, 0, 0.4]])
    assert (meta["axes"], meta["convention"]) == ("opencv", "cam_to_world")
    ray = np.linalg.solve(meta["intrinsics"], [2, 1, 1])
    xyz = np.array(meta["extrinsics"]) @ np.r_[ray * depth[1, 2], 1]
    np.testing.assert_allclose(xyz, [1.4, 2.2, 3, 1])
    assert world.render()["eye"].shape == (2, 3, 3)
    world.env.sim.render.assert_called_once()
    data.output["depth"][0, 0, 0] = 2
    world.snapshot = None
    assert world.render_snapshot()["depths"]["eye"][0, 0] == 2
    assert depth[0, 0] == 1.25


@pytest.mark.parametrize("robot", ["franka", "piperx"])
def test_controller(robot):
    spec = adapter._spec(robot)
    commands = {}
    names, links, positions = [], [], []
    for side, (joints, fingers, link) in adapter._arms(robot).items():
        q = [0.1 * (a + b) for a, b in adapter.LIMITS[robot]]
        names.extend(joints + fingers)
        positions.extend(q + [0.02, 0.02 if robot == "franka" else -0.02])
        links.append(link)
        commands[side] = SimpleNamespace(joints=q, gripper=0.5)
    data = SimpleNamespace(
        joint_pos=np.array([positions[::-1]]),
        body_link_pose_w=np.array([[[4, 6, 8, 1, 0, 0, 0]] * len(links)]),
    )
    articulation = SimpleNamespace(data=data, joint_names=names[::-1], body_names=links)
    state, proprio = adapter._robot_state(robot, articulation, np.array([3, 4, 5]))
    client = Mock()
    client.state.return_value = {
        "action_spec": spec,
        "robot_spec": spec["robot_spec"],
        "observation_spec": spec["observation_spec"],
        "robot_state": state,
        "proprio": proprio,
    }
    control = _Controller(client)
    for side in commands:
        np.testing.assert_allclose(control.pose(side)[0], [1, 2, 3.1])
        assert control.measured(side)["gripper_position"] == pytest.approx(0.04)
    control.advance(commands)
    (action,) = client.step.call_args.args
    values, joint_names = adapter._targets(robot, action, spec)
    assert list(joint_names) == names
    assert len(proprio) == len(action) == (8 if robot == "franka" else 14)
    for side, (joints, fingers, _) in adapter._arms(robot).items():
        actual = dict(zip(names, values, strict=True))
        assert [actual[j] for j in joints] == commands[side].joints
        assert [actual[j] for j in fingers] == (
            [0.02, 0.02] if robot == "franka" else [0.025, -0.025]
        )
    for bad in (action[:-1], [np.nan] * len(action)):
        with pytest.raises(ValueError):
            adapter._targets(robot, bad, spec)


def test_native_progress_is_independent_of_success():
    world = adapter.InstructMoveWorld.__new__(adapter.InstructMoveWorld)
    world.steps, world.result = 0, None
    assert world.grade()["reward"] == 0
    for progress, success in [(0.25, False), (5 / 6, False), (1.0, True)]:
        world.steps += 1
        world.result = SimpleNamespace(progress=progress, success=success)
        assert world.grade() == {
            "reward": progress,
            "success": success,
            "raw_score": progress,
            "steps": world.steps,
        }
