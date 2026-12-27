"""Fast checks without LIBERO assets, EGL or torch."""

import importlib.util
import random
import sys
import tomllib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


adapter = load("libero_pro", ROOT / "adapter.py")


def test_manifest_coverage():
    counts = Counter()
    seen = set()
    for path in ROOT.glob("tasks/*/*/task.toml"):
        data = tomllib.loads(path.read_text())
        meta = data["metadata"]["chamber"]
        kwargs = meta["world"]["adapter_kwargs"]
        suite, group, *axes = meta["tags"]
        assert suite == kwargs["suite"] == path.parents[1].name
        assert meta["episode_space"] == {"kind": "finite", "count": 50}
        assert (
            data["task"]["description"]
            == path.with_name("instruction.md").read_text().strip()
        )
        assert data["task"]["name"] not in seen
        seen.add(data["task"]["name"])
        if group == "combined":
            assert "task" not in axes and len(axes) > 1
        counts[group] += 1
    assert counts == {"single": 200, "combined": 440, "position": 99, "robustness": 320}


def test_sources_and_instruction(tmp_path, monkeypatch):
    monkeypatch.setenv("LIBERO_PRO_DATA", str(tmp_path))
    root = tmp_path / "upstream"
    bddl, archive = adapter.files(root, "libero_goal", "language", "turn_on_the_stove")
    assert bddl == tmp_path / "bddl_files/libero_goal_lan/turn_on_the_stove.bddl"
    assert (
        archive == tmp_path / "init_files/libero_goal_lan/turn_on_the_stove.pruned_init"
    )
    bddl, archive = adapter.files(root, "libero_goal", "camera_view_angle", "a")
    assert bddl == tmp_path / "bddl_files/02_camera_view_angle/bddl/libero_goal/a.bddl"
    assert archive == tmp_path / "init_files/libero_goal/a.pruned_init"
    assert (
        adapter.files(root, "libero_object", "x0.1", "b")[1].parent.name
        == "libero_object_temp_x0.1"
    )
    assert adapter.files(root, "libero_goal", "environment", "c")[1] is None
    monkeypatch.setitem(sys.modules, "adapter", adapter)
    generator = load("generate_tasks", ROOT / "generate_tasks.py")
    assert (
        generator.instruction("(:language Turn off the stove)") == "Turn off the stove"
    )
    with pytest.raises(ValueError):
        generator.instruction("(:goal ())")


def test_rgbd_skip_and_grade():
    model = NS(
        stat=NS(extent=1),
        vis=NS(map=NS(znear=0.1, zfar=10)),
        camera_name2id=lambda name: 0,
        cam_fovy=[90],
    )
    data = NS(cam_xmat=np.eye(3)[None], cam_xpos=np.zeros((1, 3)), qpos=np.arange(7))
    raw = {
        "robot0_eef_pos": np.zeros(3),
        "robot0_eef_quat": np.array([0, 0, 0, 1]),
        "robot0_gripper_qpos": np.zeros(2),
    }
    observables = {}
    for cam in adapter.CAMERAS.values():
        raw[cam + "_image"] = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        raw[cam + "_depth"] = np.array([0, 0.5]).reshape(2, 1, 1).repeat(3, axis=1)
        for suffix in ("_image", "_depth"):
            observables[cam + suffix] = NS(_enabled=True)
    refreshes = []

    def step(action):
        assert all(not o._enabled for o in observables.values())
        return raw, 0, False, {"object_poses": "private"}

    world = adapter.LiberoProWorld.__new__(adapter.LiberoProWorld)
    world.case = None
    world._steps = 0
    world.sim_env = NS(
        sim=NS(model=model, data=data),
        robots=[NS(_ref_joint_pos_indexes=slice(None))],
        _observables=observables,
        _get_observations=lambda force_update: refreshes.append(force_update) or raw,
    )
    world.env = NS(step=step, check_success=lambda: True)
    obs, _, done, _, info = world.step([0] * 7, render=False)
    assert done and not info and world.grade()["success"]
    assert set(obs) == {"robot_state", "proprio"} and not refreshes
    assert obs["robot_state"]["arms"]["arm"]["ee_pose"] == [0, 0, 0, 1, 0, 0, 0]
    assert all(o._enabled for o in observables.values())
    snap = world.render_snapshot()
    world.render()
    assert refreshes == [True]
    for name in adapter.CAMERAS:
        assert snap["images"][name][0, 0, 0] == 9
        z = snap["depths"][name]
        assert z.dtype == np.float32 and z.shape == (2, 3)
        np.testing.assert_allclose(z[:, 0], [0.1 / 0.505, 0.1])
        meta = snap["cameras_meta"][name]
        np.testing.assert_allclose(meta["extrinsics"], np.diag([1, -1, -1, 1]))
        assert meta["axes"] == "opencv" and meta["convention"] == "cam_to_world"


def test_controller_layout():
    path = ROOT.parents[1] / "chamber/src/chamber/rollout/harnesses/open_rua.py"
    if path.exists():
        controller = load("open_rua", path)._Controller
    else:
        controller = pytest.importorskip(
            "chamber.rollout.harnesses.open_rua"
        )._Controller
    world = adapter.LiberoProWorld.__new__(adapter.LiberoProWorld)
    spec = world.action_space_info()
    state = {
        "robot_spec": spec.pop("robot_spec"),
        "action_spec": spec,
        "robot_state": {
            "frame": "world",
            "arms": {"arm": {"gripper_position": [0.04, -0.04]}},
        },
    }
    ctrl = controller(NS(state=lambda: state))
    np.testing.assert_array_equal(ctrl._row(), [0] * 6 + [-1])
    np.testing.assert_allclose(ctrl.scale, [0.05] * 3 + [0.5] * 3 + [1])


def test_archived_reset_does_not_depend_on_global_rng_history(monkeypatch):
    draws = []
    world = adapter.LiberoProWorld.__new__(adapter.LiberoProWorld)
    world.states, world.occlusion, world.case = [0, 1], False, None
    world.env = NS(
        # Stand-in for LIBERO sampling fixture poses during reset.
        reset=lambda: draws.append(np.random.random(3)),
        set_init_state=lambda state: None,
        step=lambda action: ({}, 0, False, {}),
    )
    world.meta = {}
    monkeypatch.setattr(world, "_observe", lambda *a, **k: {}, raising=False)
    world.reset(1)
    np.random.random(17)
    world.reset(1)
    np.testing.assert_array_equal(*draws)


@pytest.mark.parametrize("archived", [True, False])
@pytest.mark.parametrize("failure", [None, "create", "reset", "observe"])
def test_reset_scopes_both_rngs(archived, failure):
    world = adapter.LiberoProWorld.__new__(adapter.LiberoProWorld)
    world.states = [0, 1] if archived else None
    world.env, world.occlusion, world.case = None, False, None
    draws = {}

    def sample(stage):
        draws[stage] = np.random.random(3), random.random()
        if stage == failure:
            raise RuntimeError(stage)

    def create():
        sample("create")
        return NS(
            get_sim_state=lambda: 7,
            reset=lambda: sample("reset"),
            set_init_state=lambda state: None,
            step=lambda action: ({}, 0, False, {}),
        )

    world._create = create
    world._observe = lambda: sample("observe")
    numpy_state, python_state = np.random.get_state(), random.getstate()
    if failure:
        with pytest.raises(RuntimeError, match=failure):
            world.reset(57)
    else:
        world.reset(57)
    np.testing.assert_equal(np.random.get_state(), numpy_state)
    assert random.getstate() == python_state
    if not archived:
        # Generated states seed both generators before construction with 57 % 50.
        np.testing.assert_array_equal(
            draws["create"][0], np.random.RandomState(7).random(3)
        )
        assert draws["create"][1] == random.Random(7).random()
    elif failure != "create":
        np.testing.assert_array_equal(
            draws["reset"][0], np.random.RandomState(0).random(3)
        )


def test_reset_clears_accumulated_object_property_initializers(monkeypatch):
    world = adapter.LiberoProWorld.__new__(adapter.LiberoProWorld)
    world.states, world.occlusion, world.case = [0, 1], False, None
    inits = ["stale"]
    lengths = []

    def reset_like_libero():
        inits.append("sampler")
        lengths.append(len(inits))

    world.env = NS(
        object_property_initializers=inits,
        reset=reset_like_libero,
        set_init_state=lambda state: None,
        step=lambda action: ({}, 0, False, {}),
    )
    monkeypatch.setattr(world, "_observe", lambda *a, **k: {}, raising=False)
    world.reset(0)
    world.reset(1)
    assert lengths == [1, 1]
