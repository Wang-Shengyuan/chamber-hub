"""CPU tests, including Chamber's actual Open-RUA waypoint translator."""

import importlib.util
import tomllib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from chamber.rollout.action_spec import ActionSpec
from chamber.rollout.harnesses.open_rua import _Controller

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("robolab_adapter", ROOT / "adapter.py")
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class Tensor(np.ndarray):
    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self)


def tensor(values):
    return np.asarray(values).view(Tensor)


def camera():
    return SimpleNamespace(
        data=SimpleNamespace(
            output={
                "rgb": tensor(np.full((1, 2, 3, 4), 255, dtype=np.uint8)),
                "distance_to_image_plane": tensor(
                    [[[1, -1, np.nan], [np.inf, 0.5, 2]]]
                ),
            },
            pos_w=tensor([[12, 5, 4]]),
            quat_w_ros=tensor([[0.5, 0.5, 0.5, 0.5]]),
            intrinsic_matrices=tensor([[[2, 0, 1], [0, 2, 1], [0, 0, 1]]]),
        )
    )


def test_metric_depth_and_optical_pose():
    sensors = {name: camera() for name in adapter.CAMERAS}
    snap = adapter._snapshot(sensors, np.array([10, 3, 1]))
    for name in sensors:
        rgb, depth = snap["images"][name], snap["depths"][name]
        assert rgb.shape == (2, 3, 3) and rgb.dtype == np.uint8
        assert depth.dtype == np.float32
        np.testing.assert_array_equal(depth, [[1, 0, 0], [0, 0.5, 2]])
        meta = snap["cameras_meta"][name]
        assert (meta["height"], meta["width"]) == depth.shape
        assert (meta["convention"], meta["axes"]) == ("cam_to_world", "opencv")
        ray = np.linalg.solve(meta["intrinsics"], [2, 1, 1])
        xyz = meta["extrinsics"] @ np.r_[ray * depth[1, 2], 1]
        np.testing.assert_allclose(xyz, [4, 3, 3, 1])


@pytest.mark.parametrize("success,reward", [(None, 0.4), (False, 0.4), (True, 1.0)])
def test_grade(success, reward):
    verdict = adapter._grade({"success": success}, {"score": 0.4}, 6)
    assert verdict == {
        "success": bool(success),
        "reward": reward,
        "raw_score": 0.4,
        "steps": 6,
    }


def test_skip_refresh_and_controller():
    world = adapter.RoboLabWorld.__new__(adapter.RoboLabWorld)
    world.origin = np.array([10, 3, 1])
    world.instruction = "Stack bowls"
    frames = SimpleNamespace(
        target_frame_names=["eef_frame"],
        target_pos_w=tensor([[[10.5, 3, 1.5]]]),
        target_quat_w=tensor([[[1, 0, 0, 0]]]),
    )

    class Scene(dict):
        pass

    sim = Mock()
    world.env = SimpleNamespace(
        scene=Scene(frames=SimpleNamespace(data=frames)), sim=sim
    )
    world.env.scene.sensors = {name: camera() for name in adapter.CAMERAS}
    raw = {
        "proprio_obs": {
            "arm_joint_pos": tensor([[0.1] * 7]),
            "gripper_pos": tensor([[0.25]]),
        },
        "object_state_obs": {"banana": [1, 2, 3]},
        "reward": 1,
        "success": True,
    }
    obs = world._observe(raw, render=False)
    assert set(obs) == {"instruction", "proprio", "robot_state"}
    sim.render.assert_not_called()
    images = world.render()
    snap = world.render_snapshot()
    assert images is snap["images"]
    sim.render.assert_called_once_with()
    world._observe(raw, render=False)
    assert world.render() is not images
    assert sim.render.call_count == 2
    world.low, world.high = np.r_[[-2] * 7, 0], np.r_[[2] * 7, 1]
    info = world.action_space_info()
    state = {**obs, **info, **ActionSpec.from_info(info).metadata(), "done": False}
    client = SimpleNamespace(state=lambda: state, step=Mock(return_value=state))
    controller = _Controller(client)
    assert controller.grips["arm"] == 0.75
    np.testing.assert_allclose(controller.pose("arm")[0], [0.5, 0, 0.6628])
    controller.advance({"arm": SimpleNamespace(joints=[0.2] * 7, gripper=1.0)})
    client.step.assert_called_once_with([0.2] * 7 + [0.0])


def test_inventory():
    ids, tags = set(), Counter()
    paths = list((ROOT / "tasks").glob("*/task.toml"))
    for path in paths:
        task = tomllib.loads(path.read_text())
        meta = task["metadata"]["chamber"]
        world = meta["world"]
        ids.add(world["adapter_kwargs"]["task_id"])
        tags.update(meta["tags"])
        assert world["observe"]["cameras"] == list(adapter.CAMERAS)
        assert world["max_steps"] % 15 == 0
        assert (
            task["task"]["description"]
            == path.with_name("instruction.md").read_text().strip()
        )
    assert len(paths) == len(ids) == 120
    assert [tags[k] for k in ("simple", "moderate", "complex")] == [64, 39, 17]
    assert [tags[k] for k in ("visual", "relational", "procedural")] == [84, 42, 34]
