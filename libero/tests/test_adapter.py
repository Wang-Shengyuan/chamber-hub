"""CPU-only contract tests using LIBERO's four-value step interface."""

import importlib.util
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from chamber.rollout.adapters.worker import AdapterHandler

spec = importlib.util.spec_from_file_location(
    "libero_adapter", Path(__file__).resolve().parents[1] / "adapter.py"
)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)
RGB = np.arange(8 * 12 * 3, dtype=np.uint8).reshape(8, 12, 3)
ACTION = [0.1] * 7


class OffScreenRenderEnv:
    def __init__(self, *, camera_depths, **kwargs):
        self.depths = camera_depths
        self.actions = []
        self._observables = {"agentview_image": NS(_enabled=True)}
        self.robots = [NS(_ref_joint_pos_indexes=slice(None))]
        model = NS(camera_name2id=lambda name: 0, cam_fovy=[90])
        if camera_depths:
            model.stat = NS(extent=1)
            model.vis = NS(map=NS(znear=1, zfar=2))
        data = NS(cam_xmat=[np.eye(3)], cam_xpos=[[0] * 3], qpos=np.zeros(7))
        self.sim = NS(model=model, data=data)

    def reset(self):
        self.success = self.done = False
        self.info = {}
        self.actions.clear()

    def set_init_state(self, state):
        self.state = state

    def check_success(self):
        return self.success

    def step(self, action):
        render = self._observables["agentview_image"]._enabled
        self.actions.append((list(action), render))
        obs = {
            "robot0_eef_pos": np.zeros(3),
            "robot0_eef_quat": np.array([0, 0, 0, 1]),
            "robot0_gripper_qpos": np.zeros(2),
        }
        if render:
            for camera in adapter.CAMERAS.values():
                obs[camera + "_image"] = RGB
                if self.depths:
                    obs[camera + "_depth"] = np.ones((8, 12, 1))
        return obs, 0, self.success or self.done, self.info


@pytest.fixture
def make(monkeypatch):
    benchmark = NS(
        get_task=lambda i: NS(name="pick", language="pick up the left cup"),
        get_task_init_states=lambda i: list(range(6)),
        get_task_bddl_file_path=lambda i: "pick.bddl",
    )
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setattr(adapter, "benchmarks", lambda: {"suite": lambda: benchmark})
    monkeypatch.setitem(
        sys.modules, "libero.libero.envs", NS(OffScreenRenderEnv=OffScreenRenderEnv)
    )
    return lambda **kw: adapter.make_world("suite", 0, 8, 12, **kw)


def test_hold_action_preserves_target(make):
    world = make()
    assert world.hold_action() == [0.0] * 7


def test_explicit_state_and_narrowing(make):
    world = make(allowed_init_range=[1, 4])
    assert world.reset(10)["info"]["init_state_idx"] == 4
    obs = world.reset(42, {"allowed_init_range": [2, 2], "init_state_idx": 2})
    assert obs["info"]["seed"] == 42
    assert obs["info"]["init_state_idx"] == world.env.state == 2
    assert len(world.env.actions) == 10
    assert world.reset(1)["info"]["init_state_idx"] == 1
    with pytest.raises(ValueError, match="init_state_idx"):
        world.reset(0)
    with pytest.raises(ValueError, match="init_state_idx"):
        world.reset(1, {"allowed_init_range": [2, 3]})
    assert world.env.state == 1


@pytest.mark.parametrize("idx", [-1, 6, 1.5, True, "1", None])
def test_invalid_index_fails_before_reset(make, idx):
    world = make()
    with pytest.raises(ValueError, match="init_state_idx"):
        world.reset(1, {"init_state_idx": idx})
    assert not world.env.actions


@pytest.mark.parametrize("bounds", [[0, 2], [3, 5], [3, 1], [1], [False, 4], [1.0, 3]])
def test_reject_widened_or_malformed_range(make, bounds):
    world = make(allowed_init_range=[1, 4])
    with pytest.raises(ValueError, match="allowed_init_range"):
        world.reset(2, {"allowed_init_range": bounds})
    assert not world.env.actions


@pytest.mark.parametrize(
    "kwargs",
    [
        {"allowed_init_range": [-1, 5]},
        {"allowed_init_range": [0, 6]},
        {"principal_point": "unknown"},
        {"camera_depths": "false"},
        {"stop_on_success": 1},
        {"terminal_hold_steps": -1},
        {"terminal_hold_steps": True},
    ],
)
def test_invalid_configuration(make, kwargs):
    with pytest.raises(ValueError):
        make(**kwargs)


@pytest.mark.parametrize("depth", [True, False])
def test_camera_contract(make, depth):
    world = (
        make() if depth else make(camera_depths=False, principal_point="pixel_center")
    )
    obs = world.reset()
    assert world.env.depths is depth
    assert world.action_space_info()["observation_spec"]["has_depth"] is depth
    assert obs["info"]["language"] == "pick up the left cup"
    for camera in adapter.CAMERAS:
        np.testing.assert_array_equal(obs["images"][camera], RGB[::-1])
        k = np.asarray(obs["cameras_meta"][camera]["intrinsics"])
        np.testing.assert_equal(k[:2, 2], [6, 4] if depth else [5.5, 3.5])
        if depth:
            assert (obs["depths"][camera] == 2).all()
        else:
            assert obs["depths"] == {}


def test_transient_success_and_worker_budget(make):
    world = make(stop_on_success=False)
    worker = AdapterHandler(world, max_steps=2)
    worker.reset(0)
    world.env.success = True
    step = worker.step(ACTION)
    assert step["info"]["success"] and not step["done"]
    world.env.success = False
    step = worker.step(ACTION)
    assert step["truncated"] and not step["terminated"]
    assert step["end_reason"] == "max_steps"
    assert not worker.verify()["success"]


@pytest.mark.parametrize(
    "success,info,expected",
    [
        (False, {}, (True, False)),
        (True, {"terminated": True}, (True, False)),
        (False, {"TimeLimit.truncated": True}, (False, True)),
    ],
)
def test_explicit_end_prevents_hold(make, success, info, expected):
    world = make(stop_on_success=False, terminal_hold_steps=3)
    world.reset()
    world.env.done, world.env.success, world.env.info = True, success, info
    assert world.step(ACTION)[2:4] == expected
    assert world.grade()["steps"] == 1


def test_hold_checks_final_state_once_and_resets_cache(make):
    world = make(terminal_hold_steps=3)
    worker = AdapterHandler(world, max_steps=10)
    worker.reset(0)
    world.env.success = True
    assert worker.step(ACTION)["terminated"]
    world.env.success = False
    result = worker.verify()
    assert not result["success"] and result["breakdown"]["steps"] == 4
    assert world.env.actions[-3:] == [
        (world.hold_action(), r) for r in (False, False, True)
    ]
    world.env.success = True
    assert worker.verify() == result and not world.grade()["success"]
    assert len(world.env.actions) == 14
    worker.reset(1)
    world.env.success = True
    assert worker.verify()["success"]
    assert len(world.env.actions) == 13


def test_hold_requires_every_hold_tick_to_succeed(make):
    world = make(stop_on_success=False, terminal_hold_steps=3)
    world.reset()
    ticks = iter([True, False, True])
    world.env.check_success = lambda: next(ticks)
    verdict = world.grade()
    assert not verdict["success"] and verdict["steps"] == 3


def test_reset_does_not_depend_on_global_rng_history(make):
    world = make()
    draws = []
    reset = world.env.reset
    # Stand-in for LIBERO sampling fixture poses during reset.
    world.env.reset = lambda: (reset(), draws.append(np.random.random(3)))
    before = np.random.get_state()
    world.reset(2)
    np.testing.assert_equal(np.random.get_state(), before)
    np.testing.assert_array_equal(draws[0], np.random.RandomState(0).random(3))
    np.random.random(17)
    world.reset(2)
    np.testing.assert_array_equal(*draws)


@pytest.mark.parametrize("stage", ["create", "reset", "observe"])
def test_restore_rng_on_failure(monkeypatch, make, stage):
    def fail(*args, **kwargs):
        np.random.standard_normal()
        raise RuntimeError(stage)

    if stage == "observe":
        monkeypatch.setattr(adapter.LiberoWorld, "_observe", fail)
    else:
        method = "__init__" if stage == "create" else "reset"
        monkeypatch.setattr(OffScreenRenderEnv, method, fail)
    before = np.random.get_state()
    with pytest.raises(RuntimeError, match=stage):
        make().reset(2)
    np.testing.assert_equal(np.random.get_state(), before)


def test_reset_clears_accumulated_object_property_initializers(make):
    world = make()
    world.env.object_property_initializers = ["stale"]
    lengths = []
    orig_reset = world.env.reset

    def reset_like_libero():
        world.env.object_property_initializers.append("sampler")
        lengths.append(len(world.env.object_property_initializers))
        return orig_reset()

    world.env.reset = reset_like_libero
    world.reset(0)
    world.reset(1)
    assert lengths == [1, 1]


def _simulator_pins(recipe):
    text = (Path(__file__).parents[1] / recipe).read_text().replace("\\\n", " ")
    for line in text.replace("&&", "\n").splitlines():
        if "pip install " not in line:
            continue
        args = shlex.split(line, comments=True)
        if any(arg.startswith("robosuite==") for arg in args):
            return dict(arg.split("==", 1) for arg in args if "==" in arg)
    pytest.fail(f"No robosuite install command in {recipe}")


@pytest.mark.parametrize("package", ["termcolor", "future"])
def test_libero_runtime_pins_match(package):
    # robosuite 1.4 imports termcolor and bddl 1.0.1 imports future.utils.
    # Neither declares the dependency in its package metadata.
    local = _simulator_pins("README.md")
    image = _simulator_pins("Dockerfile")
    assert local.get(package) and local[package] == image.get(package)
