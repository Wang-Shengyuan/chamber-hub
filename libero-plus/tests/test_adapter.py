"""CPU-only contract tests. No LIBERO or assets required."""

import importlib.util
import sys
import tomllib
from itertools import product
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("plus_adapter", ROOT / "adapter.py")
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


def test_inventory():
    counts = {}
    for path in ROOT.glob("tasks/*/*/task.toml"):
        meta = tomllib.loads(path.read_text())["metadata"]["chamber"]
        args = meta["world"]["adapter_kwargs"]
        key = args["suite"], args["axis"]
        assert key not in counts and list(key) == meta["tags"]
        assert meta["episode_space"]["kind"] == "finite"
        counts[key] = meta["episode_space"]["count"]
    suites = ["libero_" + suffix for suffix in ("spatial", "object", "goal", "10")]
    assert set(counts) == set(product(suites, adapter.AXES))
    assert [
        sum(n for (s, _), n in counts.items() if s == suite) for suite in suites
    ] == [2402, 2518, 2591, 2519]


def test_mapping_uses_official_ids_and_rejects_drift():
    rows = [
        {"id": i, "name": str(i), "category": adapter.AXES[axis]}
        for i, axis in enumerate(["camera", "robot", "camera"], 1)
    ]
    bench = NS(n_tasks=3, get_task=lambda i: NS(name=str(i + 1)))
    groups = adapter.group_variants(rows[::-1], bench)
    assert [row["id"] for row in groups["camera"]] == [1, 3]
    assert groups["robot"] == [rows[1]]
    for bad in [
        rows[:2],
        [rows[0], rows[0], rows[2]],
        [*rows[:2], dict(rows[2], name="wrong")],
    ]:
        with pytest.raises(ValueError):
            adapter.group_variants(bad, bench)


@pytest.fixture
def world(monkeypatch):
    monkeypatch.setattr(adapter, "suite_tasks", lambda _: (None, {"camera": []}))
    world = adapter.make_world("libero_goal", "camera", 2, 4)
    world.env = NS(noise=0, check_success=lambda: True)
    world._steps = 0
    world._dirty = False
    raw = {
        "robot0_eef_pos": np.array([1, 2, 3]),
        "robot0_eef_quat": np.array([0, 0, 0.6, 0.8]),
        "robot0_gripper_qpos": np.array([0.03, -0.03]),
    }
    observables = {}
    for camera in adapter.CAMERAS.values():
        for suffix, channels in [("_image", 3), ("_depth", 1)]:
            key = camera + suffix
            raw[key] = np.zeros(
                (2, 4, channels), dtype=np.uint8 if channels == 3 else float
            )
            raw[key][0] = 42 if channels == 3 else 1
            observables[key] = NS(_enabled=True, is_enabled=lambda: True)
    sim = NS(
        forward=Mock(),
        model=NS(
            stat=NS(extent=2),
            vis=NS(map=NS(znear=0.01, zfar=5)),
            camera_name2id=list(adapter.CAMERAS.values()).index,
            cam_fovy=[90, 60],
        ),
        data=NS(
            cam_xmat=np.array([np.eye(3)] * 2),
            cam_xpos=np.zeros((2, 3)),
            qpos=np.arange(7),
        ),
    )
    world.raw = raw
    world.sim_env = NS(
        sim=sim,
        robots=[NS(_ref_joint_pos_indexes=slice(7))],
        _observables=observables,
        _get_observations=Mock(return_value=raw),
        step=Mock(return_value=(raw, 0, False, {"hidden": 1})),
    )
    return world


def test_reset_selects_exact_variant_and_state_zero(world, monkeypatch):
    env = Mock(env=world.sim_env, noise=0, language_instruction="open the drawer")
    factory = Mock(return_value=env)
    monkeypatch.setitem(
        sys.modules, "libero.libero.envs", NS(OffScreenRenderEnv=factory)
    )
    world.env = None
    world.variants = [{"id": 3}, {"id": 19}]
    world.benchmark = Mock()
    world.benchmark.get_task_bddl_file_path.side_effect = lambda i: f"variant-{i}.bddl"
    world.benchmark.get_task_init_states.side_effect = lambda i: [f"state-{i}", "wrong"]
    for seed, index in [(0, 2), (1, 18), (2, 2)]:
        obs = world.reset(seed)
        assert obs["info"]["task_id"] == index
        assert obs["instruction"] == "open the drawer"
        assert factory.call_args.kwargs["bddl_file_name"] == f"variant-{index}.bddl"
        env.set_init_state.assert_called_with(f"state-{index}")
        assert world.grade()["steps"] == 0


def test_skip_refresh_alignment_and_dynamic_calibration(world):
    captures = []

    def read_sensors(force_update):
        assert force_update
        captures.append(all(o._enabled for o in world.sim_env._observables.values()))
        return world.raw

    world.sim_env._get_observations.side_effect = read_sensors
    obs, reward, done, _, info = world.step([0] * 7, render=False)
    assert "images" not in obs and "depths" not in obs
    assert done and reward == 1 and info == {"success": True}
    assert world.grade() == {"success": True, "reward": 1.0, "steps": 1}
    assert captures == [False]
    assert all(o._enabled for o in world.sim_env._observables.values())
    snapshot = world.render_snapshot()
    for name, depth in snapshot["depths"].items():
        assert depth.dtype == np.float32
        np.testing.assert_allclose(depth[:, 0], [0.02, 10])
        assert snapshot["images"][name][:, 0, 0].tolist() == [0, 42]
    camera = snapshot["cameras_meta"]["agentview"]
    np.testing.assert_allclose(camera["intrinsics"], [[1, 0, 2], [0, 1, 1], [0, 0, 1]])
    np.testing.assert_allclose(camera["extrinsics"], np.diag([1, -1, -1, 1]))
    world.sim_env.sim.data.cam_xpos[0] = [1, 2, 3]
    pose = world.render_snapshot()["cameras_meta"]["agentview"]["extrinsics"]
    np.testing.assert_allclose(np.array(pose)[:3, 3], [1, 2, 3])
    assert captures == [False, True]


def test_open_rua_controller(world, monkeypatch):
    src = ROOT.parents[1] / "chamber/src"
    if src.is_dir():
        monkeypatch.syspath_prepend(str(src))
    from chamber.rollout.harnesses.open_rua import _Controller

    robot = world._observe(False)["robot_state"]
    assert robot["arms"]["arm"]["ee_pose"] == [1, 2, 3, 0.8, 0, 0, 0.6]
    spec = world.action_space_info()
    state = {
        "action_spec": spec,
        "robot_spec": spec["robot_spec"],
        "robot_state": robot,
    }
    client = NS(state=lambda: state, step=Mock(return_value=state))
    controller = _Controller(client)
    assert controller.mode == "pose_delta" and controller.frame == "world"
    np.testing.assert_allclose(controller.scale, [0.05] * 3 + [0.5] * 3 + [1])
    controller._apply(controller._row())
    client.step.assert_called_once_with([0] * 6 + [-1])
