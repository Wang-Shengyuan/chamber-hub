"""Exercise upstream API boundaries without a simulator or assets."""

import random
import runpy
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

ADAPTER = Path(__file__).resolve().parents[1] / "adapter.py"


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    make_world = runpy.run_path(str(ADAPTER))["make_world"]
    base = SimpleNamespace()
    calls = []
    path = tmp_path / "envs/_base_task.py"
    path.parent.mkdir()
    path.touch()
    configs = tmp_path / "task_config"
    configs.mkdir()
    (tmp_path / "robot").mkdir()
    files = {
        configs / "demo_clean.yml": {
            "embodiment": ["aloha-agilex"],
            "camera": {
                "collect_head_camera": True,
                "head_camera_type": "rgb",
                "collect_wrist_camera": True,
                "wrist_camera_type": "rgb",
            },
            "data_type": {"depth": True},
        },
        configs / "_embodiment_config.yml": {"aloha-agilex": {"file_path": "robot"}},
        configs / "_camera_config.yml": {"rgb": {"w": 2, "h": 2}},
        tmp_path / "robot/config.yml": {
            "static_camera_list": [{"name": "front_camera", "type": "rgb"}],
        },
    }
    for file, config in files.items():
        file.write_text(yaml.safe_dump(config))
    monkeypatch.setenv("ROBOTWIN_ROOT", str(tmp_path))
    monkeypatch.syspath_prepend(str(tmp_path))

    class UnStableError(Exception):
        pass

    class Camera:
        def __init__(self, name):
            self.name = name

        def get_picture(self, channel):
            calls.append((channel, self.name))
            return -np.ones((2, 2, 4), dtype=np.float32)

    class Robot:
        left_entity = right_entity = SimpleNamespace(
            get_active_joints=lambda: [0, 1], get_qpos=lambda: np.zeros(2)
        )
        left_gripper = right_gripper = ((0, 1, 0), (1, 1, 0))

        def _pilot_set_planner(self, seed):
            calls.append(("planner", seed))
            self.left_planner = object()
            self.right_planner = object()

        set_planner = _pilot_set_planner

        def get_left_arm_real_jointState(self):
            return [0.0] * 7

        get_right_arm_real_jointState = get_left_arm_real_jointState

        def get_left_ee_pose(self):
            return [0.0] * 7

        get_right_ee_pose = get_left_ee_pose

    class Scene:
        pass

    class Task:
        task_name = "demo"
        step_lim = 5
        fail_setup = False
        fail_obs = False
        unstable = None

        def setup_demo(self, seed, **kwargs):
            calls.append(("setup", seed))
            self.take_action_cnt = 0
            self.engine = base.sapien.Engine()
            self.renderer = base.sapien.SapienRenderer()
            self.scene = Scene()
            self.scene.actor = seed
            if self.fail_setup:
                Task.fail_setup = False
                raise RuntimeError("invalid renderer")
            if seed == self.unstable:
                raise UnStableError
            self.robot = base.Robot()
            self.robot.set_planner(seed)
            names = ["head_camera", "front_camera"]
            self.cameras = SimpleNamespace(
                static_camera_name=names,
                static_camera_list=list(map(Camera, names)),
                static_camera_num=2,
                collect_wrist_camera=True,
                left_camera=Camera("left_camera"),
                right_camera=Camera("right_camera"),
            )

        def get_obs(self):
            if self.fail_obs:
                raise RuntimeError("capture")
            names = list(self.cameras.static_camera_name)
            assert len(names) == self.cameras.static_camera_num
            if self.cameras.collect_wrist_camera:
                names += ["left_camera", "right_camera"]
            obs = {}
            for name in names:
                calls.append(("rgb", name))
                obs[name] = {
                    "rgb": np.full((2, 2, 3), self.scene.actor, np.uint8),
                    "intrinsic_cv": np.eye(3),
                    "extrinsic_cv": np.eye(4)[:3],
                }
            return {"observation": obs}

        def check_success(self):
            return self.take_action_cnt == 2

        def take_action(self, qpos, action_type):
            assert action_type == "qpos"
            self.take_action_cnt += 1
            calls.append(("tick", qpos.tolist()))

        def close_env(self):
            calls.append(("close", self.scene.actor))

    base.Robot = Robot
    base.sapien = SimpleNamespace(Engine=object, SapienRenderer=object)
    modules = {
        "envs._base_task": base,
        "envs.demo": SimpleNamespace(demo=Task),
        "envs.utils": SimpleNamespace(ArmTag=object, get_face_prod=None),
        "envs.utils.create_actor": SimpleNamespace(UnStableError=UnStableError),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return SimpleNamespace(
        world=lambda **kw: make_world("demo", **kw),
        base=base,
        task=Task,
        calls=calls,
        unstable_error=UnStableError,
    )


def test_clutter_ranges_are_fresh_across_reused_scenes_and_retries(runtime):
    original = runtime.task.setup_demo
    ranges = []

    # Deliberately reproduce the upstream signature and in-place table bias.
    def clutter(self, count=10, xlim=[-2, 2], ylim=[-1, 1], *, zlim=[3]):  # noqa: B006
        xlim[0] += 1
        ylim[0] += 2
        zlim[0] += 3
        ranges.append((count, xlim[0], ylim[0], zlim[0]))

    def setup(self, **kwargs):
        self.get_cluttered_table()
        self.get_cluttered_table(5, [9], zlim=[10])
        original(self, **kwargs)

    runtime.task.get_cluttered_table = clutter
    runtime.task.setup_demo = setup
    runtime.task.unstable = 4
    world = runtime.world(reuse_renderer=True)
    with pytest.raises(runtime.unstable_error):
        world.reset(4)
    world.reset(5)
    world.reset(6)
    assert ranges == [(10, -1, 1, 6), (5, 10, 1, 13)] * 3
    assert clutter.__defaults__ == (10, [-2, 2], [-1, 1])
    assert clutter.__kwdefaults__ == {"zlim": [3]}
    assert world.env.get_cluttered_table.__func__ is clutter
    world.close()


def test_clutter_guard_leaves_fixed_upstream_methods_alone(runtime):
    def clutter(self, xlim=None, ylim=None, zlim=None):
        pass

    runtime.task.get_cluttered_table = clutter
    world = runtime.world()
    assert world._clutter is None
    world.reset(1)
    assert world.env.get_cluttered_table.__func__ is clutter
    world.close()


def test_defaults_and_same_exposure(runtime):
    world = runtime.world()
    first = world.reset(7)
    assert set(first["images"]) == set(first["depths"]) == set(first["cameras_meta"])
    assert len(first["images"]) == 4
    assert ("planner", 7) in runtime.calls
    for z in first["depths"].values():
        np.testing.assert_array_equal(z, np.ones((2, 2)))
    engine, renderer = world.env.engine, world.env.renderer
    calls = list(runtime.calls)
    world.render_snapshot()
    assert calls == runtime.calls
    world.reset(8)
    assert world.env.engine is not engine and world.env.renderer is not renderer
    world.close()


def test_legacy_rig_skips_unused_exposures_and_restores_on_error(runtime):
    world = runtime.world(cameras=["head_camera"], include_depth=False)
    obs = world.reset(1)
    assert list(obs["images"]) == ["head_camera"]
    assert not obs["depths"] and list(obs["cameras_meta"]) == ["head_camera"]
    assert not world.action_space_info()["observation_spec"]["has_depth"]
    assert not world.args["data_type"]["depth"]
    assert [c for c in runtime.calls if c[0] in ("Position", "rgb")] == [
        ("rgb", "head_camera")
    ]
    rig = world.env.cameras
    assert rig.collect_wrist_camera and rig.static_camera_num == 2
    world.images = None
    world.env.fail_obs = True
    with pytest.raises(RuntimeError, match="capture"):
        world.render()
    assert rig.collect_wrist_camera and len(rig.static_camera_list) == 2
    world.close()


def test_native_camera_selection_and_subset_depth(runtime):
    def capture(self, *, cameras, include_depth=True):
        assert cameras == ("left_camera",)
        runtime.calls.append(("depth", include_depth))
        return {
            "observation": {
                "left_camera": {
                    "rgb": np.zeros((2, 2, 3), np.uint8),
                    "intrinsic_cv": np.eye(3),
                    "extrinsic_cv": np.eye(4),
                }
            }
        }

    runtime.task.get_obs = capture
    for enabled in (False, True):
        world = runtime.world(cameras=["left_camera"], include_depth=enabled)
        obs = world.reset()
        assert bool(obs["depths"]) == enabled
        assert ("depth", enabled) in runtime.calls
        world.close()
    assert [c for c in runtime.calls if c[0] == "Position"] == [
        ("Position", "left_camera")
    ]
    for bad in ([], ["missing"]):
        with pytest.raises(ValueError):
            runtime.world(cameras=bad)


def test_reuse_requires_scene_disposal_and_clean_handles(runtime):
    original = runtime.base.sapien
    world = runtime.world(reuse_renderer=True)
    world.reset(1)
    engine, renderer = world.env.engine, world.env.renderer
    old = weakref.ref(world.env.scene)
    world.step([0] * 14)
    obs = world.reset(2)
    assert old() is None
    assert world.env.engine is engine and world.env.renderer is renderer
    assert world.env.scene.actor == 2 and world.grade()["steps"] == 0
    assert obs["images"]["head_camera"][0, 0, 0] == 2
    retained = world.env.scene
    world.reset(3)
    assert retained.actor == 2 and world.env.renderer is not renderer
    assert runtime.base.sapien is original
    world.close()
    world.close()
    assert world._handles is None and world.env is None
    assert [s for op, s in runtime.calls if op == "close"] == [1, 2, 3]


def test_reuse_failure_retries_same_seed_and_discards_pair(runtime):
    world = runtime.world(reuse_renderer=True)
    world.reset(10)
    engine = world.env.engine
    runtime.task.fail_setup = True
    result = world.reset(20)
    assert world.env.engine is not engine
    assert result["info"]["scene_seed"] == 20
    assert runtime.calls.count(("setup", 20)) == 2
    assert runtime.calls.count(("close", 20)) == 1
    assert not world.reuse_renderer
    world.close()


@pytest.mark.parametrize("bounds", [[-1, 2], [0, 2**32], [3, 1], [True, 2], [0.1, 2]])
def test_invalid_constructor_seed_range(runtime, bounds):
    with pytest.raises(ValueError, match="allowed_seed_range"):
        runtime.world(allowed_seed_range=bounds)


def test_independent_scene_seed_and_narrowing(runtime):
    runtime.task.unstable = 4
    world = runtime.world(allowed_seed_range=[3, 6])
    with pytest.raises(runtime.unstable_error):
        world.reset(99, {"scene_seed": 4, "allowed_seed_range": [4, 5]})
    info = world.reset(99, {"scene_seed": 5, "allowed_seed_range": [4, 5]})["info"]
    assert info["seed"] == info["requested_seed"] == 99
    assert info["scene_seed"] == 5
    assert world.reset(3)["info"]["scene_seed"] == 3
    for bounds in ([2, 6], [3, 7], [5, 4], [True, 4], [4], None):
        with pytest.raises(ValueError, match="allowed_seed_range"):
            world.reset(4, {"allowed_seed_range": bounds})
    for bad in (2, 7, True, 4.0, None):
        with pytest.raises(ValueError, match="scene_seed"):
            world.reset(4, {"scene_seed": bad})
    assert [s for op, s in runtime.calls if op == "setup"] == [4, 5, 3]
    world.close()


@pytest.mark.parametrize("limit", [5, 2**32 - 1])
def test_no_retry_past_scene_bound(runtime, limit):
    runtime.task.unstable = limit
    world = runtime.world()
    with pytest.raises(runtime.unstable_error):
        world.reset(42, {"scene_seed": limit, "allowed_seed_range": [0, limit]})
    assert [s for op, s in runtime.calls if op == "setup"] == [limit]
    world.close()


def test_unstable_never_borrows_adjacent_seed(runtime):
    runtime.task.unstable = 4
    world = runtime.world(reuse_renderer=True, lazy_planner=True)
    before = random.getstate()
    with pytest.raises(runtime.unstable_error):
        world.reset(4)
    assert world.env is None and random.getstate() == before
    result = world.reset(5)
    assert random.getstate() == before
    assert result["info"] == {
        "task_name": "demo",
        "seed": 5,
        "requested_seed": 5,
        "scene_seed": 5,
        "config_name": "demo_clean",
    }
    assert [s for op, s in runtime.calls if op == "setup"] == [4, 5]
    assert world.grade()["native_scores"]["scene_plan"] == {"source": "raw"}
    world.close()


def test_expert_seed_plan_replays_across_workers_and_shards(runtime):
    def play_once(self):
        self.plan_success = self.scene.actor != 6
        self.take_action_cnt = 0 if self.scene.actor == 7 else 2

    runtime.task.play_once = play_once
    runtime.task.unstable = 4
    planner = runtime.world(allowed_seed_range=[4, 8])
    plan = planner.plan_scene_seeds(start=4, count=2)
    assert plan == [5, 8]
    assert planner.env is None
    assert [s for op, s in runtime.calls if op == "close"] == [4, 5, 6, 7, 8]
    a, b = runtime.world(scene_seeds=plan), runtime.world(scene_seeds=plan)
    try:
        assert b.reset(1)["info"]["scene_seed"] == 8
        assert a.reset(0)["info"]["scene_seed"] == 5
        assert b.reset(0)["info"]["scene_seed"] == 5
        receipt = a.grade()["native_scores"]["scene_plan"]
        assert receipt == b.grade()["native_scores"]["scene_plan"]
        assert receipt["source"] == "manifest" and receipt["count"] == 2
        assert len(receipt["sha256"]) == 64
        with pytest.raises(ValueError, match="index"):
            a.reset(2)
        with pytest.raises(ValueError, match="override"):
            b.reset(1, {"scene_seed": 5})
        with pytest.raises(ValueError, match="unique"):
            runtime.world(scene_seeds=[5, 5])
        with pytest.raises(RuntimeError, match="Only 1/2"):
            planner.plan_scene_seeds(start=8, count=2)
    finally:
        a.close()
        b.close()


@pytest.mark.parametrize("side", ["left", "right"])
def test_public_object_instruction(runtime, side):
    runtime.task.task_name = f"place_a2b_{side}"
    runtime.task.selected_modelname_A = "057_toycar"
    runtime.task.selected_modelname_B = "112_tea-box"
    world = runtime.world()
    obs = world.reset()
    assert obs["instruction"] == f"Place the toy car to the {side} of the tea box."
    assert obs["info"]["A"] == "057_toycar"
    runtime.task.selected_modelname_A = "047_mouse"
    assert "the mouse" in world.reset(1)["instruction"]
    world.close()


def test_qpos_planner_is_lazy_and_ticks_and_grades_are_native(runtime):
    world = runtime.world(lazy_planner=True)
    cls = runtime.base.Robot
    world.reset(5)
    assert runtime.base.Robot is cls
    assert world.step([0] * 14, render=False)[1:4] == (0, False, False)
    assert world.step([0] * 14)[1:4] == (1, True, False)
    assert ("planner", 5) not in runtime.calls
    robot = world.env.robot
    assert robot.left_planner is not robot.right_planner
    assert runtime.calls.count(("planner", 5)) == 1
    world.close()


def test_other_planners_are_untouched(runtime):
    world = runtime.world(lazy_planner=True)
    world.args["action_mode"] = "ee"
    world.reset(2)
    assert ("planner", 2) in runtime.calls
    world.close()
    runtime.base.Robot.set_planner = lambda self, seed: runtime.calls.append(
        ("other", seed)
    )
    world = runtime.world(lazy_planner=True)
    world.reset(3)
    assert ("other", 3) in runtime.calls
    world.close()


def test_first_frame_error_discards_reused_renderer(runtime):
    world = runtime.world(reuse_renderer=True)
    world.reset(1)
    old = world.env.renderer
    capture = runtime.task.get_obs

    def broken(self):
        if self.renderer is old:
            raise RuntimeError("stale renderer")
        return capture(self)

    runtime.task.get_obs = broken
    assert world.reset(2)["info"]["scene_seed"] == 2
    assert world.env.renderer is not old
    assert runtime.calls.count(("setup", 2)) == 2
    world.close()
