"""Public RGB-D and kinematic contracts without simulator installations."""

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from chamber.rollout.action_spec import ActionSpec
from chamber.rollout.adapters.worker import AdapterHandler
from chamber.rollout.harnesses.open_rua import _Controller
from chamber.rollout.session_bridge import WarmWorldBridge

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    return runpy.run_path(str(ROOT / name / "adapter.py"))


def controller(info, obs):
    state = {**info, **ActionSpec.from_info(info).metadata(), **obs}
    return _Controller(SimpleNamespace(state=lambda: state))


def check_snapshot(obs, name, shape):
    camera = obs["cameras_meta"][name]
    z = obs["depths"][name]
    assert camera["convention"] == "cam_to_world" and camera["axes"] == "opencv"
    assert (camera["height"], camera["width"]) == z.shape == shape
    assert z.dtype == np.float32 and np.isfinite(z).all()
    assert obs["images"][name].shape == (*shape, 3)
    assert obs["images"][name].dtype == np.uint8
    pose = np.array(camera["extrinsics"])
    np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3))
    np.testing.assert_allclose(pose[3], [0, 0, 0, 1])
    return np.array(camera["intrinsics"]), pose


@pytest.mark.parametrize(
    "name,cls",
    [("libero", "LiberoWorld"), ("libero-pro", "LiberoProWorld")],
)
def test_early_terminal_chunk_uses_one_fresh_snapshot(name, cls):
    adapter = module(name)
    world = object.__new__(adapter[cls])
    world._steps = 0
    world.case = None
    model = SimpleNamespace(
        stat=SimpleNamespace(extent=1),
        vis=SimpleNamespace(map=SimpleNamespace(znear=1, zfar=2)),
        camera_name2id=lambda name: 0,
        cam_fovy=[90],
    )
    data = SimpleNamespace(cam_xmat=[np.eye(3)], cam_xpos=[[0] * 3], qpos=np.zeros(7))
    stale = {
        "robot0_eef_pos": np.zeros(3),
        "robot0_eef_quat": np.array([0, 0, 0, 1]),
        "robot0_gripper_qpos": np.zeros(2),
    }
    reads = []

    def capture(force_update):
        reads.append(force_update)
        data.cam_xpos[0] = [1] * 3
        data.qpos[:] = 1
        raw = dict(stale, robot0_eef_pos=np.ones(3), robot0_gripper_qpos=np.ones(2))
        for camera in adapter["CAMERAS"].values():
            raw[camera + "_image"] = np.full((4, 4, 3), 7, np.uint8)
            raw[camera + "_depth"] = np.ones((4, 4, 1))
        return raw

    world.sim_env = SimpleNamespace(
        sim=SimpleNamespace(model=model, data=data),
        robots=[SimpleNamespace(_ref_joint_pos_indexes=slice(None))],
        _get_observations=capture,
    )
    world.env = SimpleNamespace(
        step=lambda action: (stale, 0, True, {}), check_success=lambda: True
    )
    result = AdapterHandler(world, max_steps=3).step_chunk([[0] * 7] * 3)
    assert result["done"] and result["applied_steps"] == 1 and reads == [True]
    obs = result["observation"]
    for camera in adapter["CAMERAS"]:
        assert (obs[camera] == 7).all() and (obs["depths"][camera] == 2).all()
        assert obs["cameras_meta"][camera]["extrinsics"][0][3] == 1
    np.testing.assert_array_equal(obs["proprio"], [1, 1, 1, 0, 0, 0, 1, 1, 1])
    arm = obs["robot_state"]["arms"]["arm"]
    assert arm["ee_pose"] == [1, 1, 1, 1, 0, 0, 0]
    assert arm["joint_positions"] == [1] * 7
    assert arm["gripper_position"] == [1, 1]


@pytest.mark.parametrize("name", ["libero", "libero-pro", "libero-plus", "robocasa"])
def test_camera_skip_restores_only_previously_enabled_sensors(name):
    adapter = module(name)

    class Sensor:
        def __init__(self, enabled):
            self._enabled = enabled

        def is_enabled(self):
            return self._enabled

    sensors = {
        cam + suffix: Sensor(suffix == "_image")
        for cam in adapter["CAMERAS"].values()
        for suffix in ("_image", "_depth")
    }
    env = SimpleNamespace(_observables=sensors)
    original = [s._enabled for s in sensors.values()]
    with adapter["_skip_cameras"](env):
        assert not any(s._enabled for s in sensors.values())
    assert [s._enabled for s in sensors.values()] == original
    with pytest.raises(RuntimeError, match="step"), adapter["_skip_cameras"](env):
        raise RuntimeError("step")
    assert [s._enabled for s in sensors.values()] == original


def test_plus_restores_cameras_even_if_disabling_fails():
    adapter = module("libero-plus")
    sensor = SimpleNamespace(_enabled=True, is_enabled=lambda: True)
    env = SimpleNamespace(_observables={"agentview_image": sensor})
    with (
        pytest.raises(KeyError, match="agentview_depth"),
        adapter["_skip_cameras"](env),
    ):
        pytest.fail("missing sensor")
    assert sensor._enabled


@pytest.mark.parametrize("flip", [False, True])
def test_kitchen_aligned_depth_and_deferred_refresh(flip):
    m = module("robocasa")
    world = object.__new__(m["KitchenWorld"])
    world.flip = flip
    model = SimpleNamespace(
        stat=SimpleNamespace(extent=2),
        vis=SimpleNamespace(map=SimpleNamespace(znear=0.5, zfar=5)),
        camera_name2id=lambda name: 0,
        cam_fovy=[90],
    )
    data = SimpleNamespace(
        cam_xmat=[np.eye(3)], cam_xpos=[[1, 2, 3]], qpos=np.arange(11)
    )
    robot = SimpleNamespace(_ref_arm_joint_pos_indexes=list(range(4, 11)))
    raw = {
        "robot0_gripper_qpos": np.array([0.03, -0.03]),
        "robot0_base_pos": np.zeros(3),
        "robot0_base_quat": np.array([0, 0, 0, 1]),
        "robot0_base_to_eef_pos": np.ones(3),
        "robot0_base_to_eef_quat": np.array([0, 0, 0, 1]),
        "robot0_eef_pos": np.array([1, 2, 2]),
        "robot0_eef_quat_site": np.array([0, 1, 0, 0]),
    }
    sensors = {}
    for cam in m["CAMERAS"].values():
        raw[cam + "_image"] = np.full((2, 4, 3), 255, np.uint8)
        raw[cam + "_image"][0] = 0
        raw[cam + "_depth"] = np.array([[0] * 4, [1, np.inf, np.nan, 1]])[..., None]
        for suffix in ("_image", "_depth"):
            sensors[cam + suffix] = SimpleNamespace(_enabled=True)
    reads = []

    def step(action):
        assert not any(s._enabled for s in sensors.values())
        return raw, 0, False, {}

    world.env = world.sim_env = SimpleNamespace(
        sim=SimpleNamespace(model=model, data=data),
        robots=[robot],
        action_dim=12,
        _observables=sensors,
        step=step,
        _check_success=lambda: False,
        _get_observations=lambda force_update: reads.append(force_update) or raw,
    )
    world.steps = 0
    state = world.step(np.zeros(12), render=False)[0]
    assert (
        not reads
        and "depths" not in state
        and all(s._enabled for s in sensors.values())
    )
    arm = state["robot_state"]["arms"]["arm"]
    ctl = controller(world.action_space_info(), state)
    assert ctl.frame == "base" and ctl.mode == "pose_delta"
    assert ctl.scale.tolist() == [0.05] * 3 + [0.5] * 3 + [1.0] * 6
    assert ctl._row()[7:].tolist() == [0, 0, 0, 0, -1]
    assert arm["joint_positions"] == list(range(4, 11))
    assert arm["ee_pose"] == [1, 2, 2, 0, 0, 1, 0]
    obs = world.render_snapshot()
    world.render()
    assert reads == [True]
    k, pose = check_snapshot(obs, "left", (2, 4))
    np.testing.assert_allclose(k, [[1, 0, 2], [0, 1, 1], [0, 0, 1]])
    np.testing.assert_allclose(pose @ [0, 0, 1, 1], [1, 2, 2, 1])
    np.testing.assert_allclose(
        obs["depths"]["left"], np.where(obs["images"]["left"][..., 0], 10, 1)
    )


def test_prepare_coffee_success_is_private_until_grading(tmp_path):
    world = object.__new__(module("robocasa")["KitchenWorld"])
    world.env = world.sim_env = SimpleNamespace(
        action_dim=12,
        step=lambda action: ({}, 1, True, {"mug_under_dispenser_at_start": True}),
        _check_success=lambda: True,
    )
    world.steps = 0
    world._observe = lambda render: {"images": {"left": np.zeros((2, 2, 3), np.uint8)}}
    world.reset = lambda seed, options: dict(
        world._observe(True), instruction="Prepare coffee"
    )
    handler = AdapterHandler(world, max_steps=1800, cameras=["left"])
    initial = handler.reset(0, {"_chamber_agent_session": True})
    bridge = WarmWorldBridge(handler, seed=0, observation=initial, workspace=tmp_path)
    result = handler.step([0.0] * 12)
    bridge._observe(result["observation"], done=result["done"], steps=1)
    public = bridge.handle("GET", "/state", {})
    assert not public["done"] and public["step"] == 1
    assert (
        not {"success", "reward", "raw_score", "mug_under_dispenser_at_start"}
        & public.keys()
    )
    assert not public["info"]
    assert handler.verify()["success"]


def test_dojo_camera_uses_lane_origin_once():
    m = module("robodojo")
    rig = SimpleNamespace(
        camera_names=[["head"]] * 8,
        get_camera_intrinsics=lambda i, lane: np.eye(3),
        get_camera_extrinsics=lambda i, lane: np.array(
            [[1.0, 0, 0, lane + 1], [0, 1, 0, 4], [0, 0, 1, 2], [0, 0, 0, 1]]
        ),
    )
    vision = {"head": {"color": np.zeros((1, 2, 4), np.uint8), "depth": [[2, np.inf]]}}
    for lane in (0, 7):
        obs = m["_snapshot"](vision, rig, lane, np.array([lane, 3, 0]))
        _, pose = check_snapshot(obs, "head", (1, 2))
        np.testing.assert_allclose(pose @ [0, 0, 2, 1], [1, 1, 0, 1])
        assert obs["depths"]["head"].tolist() == [[2, 0]]
    world = object.__new__(m["RoboDojoWorld"])
    world.num_envs = 8
    assert not world.action_space_info()["observation_spec"]["has_depth"]


@pytest.mark.parametrize(
    "robot,dof,hands,sides",
    [
        ("panda", 7, 1, ["panda"]),
        ("fr3_sharpa", 7, 22, ["fr3"]),
        ("arx5", 6, 1, ["right", "left"]),
        ("arx5_sharpa", 6, 22, ["right", "left"]),
    ],
)
def test_rua_sdk_order_and_public_arm_names(robot, dof, hands, sides):
    world = object.__new__(module("ruabench")["RUABenchWorld"])
    world.arms = dict.fromkeys(
        sides,
        SimpleNamespace(
            name=robot,
            arm_joint_names=range(dof),
            hand_joint_names=range(hands),
            gripper_max_width_m=None if hands > 1 else 0.08,
        ),
    )
    world.dim = (dof + hands) * len(sides)
    world._limits()
    spec = world.action_space_info()
    states = {}
    for i, side in enumerate(sides):
        states[side] = {
            "joint_position": np.full((1, dof), i),
            "hand_joint_position" if hands > 1 else "gripper_width": np.zeros(
                (1, hands)
            ),
            "ee_world": [i, 0, 1, 1, 0, 0, 0],
        }
    raw = {
        "proprio": states if len(sides) > 1 else states[sides[0]],
        "instruction": ["move"],
        "images": {},
    }
    obs = world._observe(raw)
    ctl = controller(spec, obs)
    assert ctl.mode == "joint_abs"
    assert len(ctl._row()) == world.dim
    for name, (_, grip) in ctl.indices.items():
        assert len(grip) == hands
        if hands > 1:
            assert len(ctl.arms[name]["gripper"]["close"]) == hands
            assert ctl.grips[name] == 1
    names = sides if len(sides) > 1 else ["arm"]
    assert spec["observation_spec"]["has_depth"]
    assert list(spec["robot_spec"]["arms"]) == list(obs["robot_state"]["arms"]) == names
    for i, side in enumerate(names):
        assert obs["robot_state"]["arms"][side]["ee_pose"][0] == i
        assert obs["proprio"][i * (dof + hands)] == i
        assert spec["robot_spec"]["arms"][side]["dof"] == dof


@pytest.mark.parametrize("width", [1, 20])
def test_whole_body_hold_and_hand_vectors(tmp_path, monkeypatch, width):
    monkeypatch.syspath_prepend(str(ROOT / "geniesim"))
    world = object.__new__(module("geniesim")["World"])
    world.conf = tmp_path
    world.bench = SimpleNamespace(args=SimpleNamespace(task_name="pick"))
    (tmp_path / "eval_tasks").mkdir()
    (tmp_path / "eval_tasks/pick.json").write_text(
        json.dumps({"robot": {"robot_cfg": "test.json", "free_base": True}})
    )
    cfg = {
        "left_arm_joints": range(7),
        "right_arm_joints": range(7),
        "gripper_joints": range(2 * width),
        "init_gripper_open": [1.0, 1.0] if width == 1 else [0.0] * (2 * width),
        "waist_joints": range(3),
        "head_joints": range(2),
    }
    monkeypatch.setitem(
        sys.modules,
        "geniesim_benchmark.utils.name_utils",
        SimpleNamespace(ROBOT_CONFIGS={"test": cfg}, robot_type_mapping=str),
    )
    world._configure()
    spec = world.action_space_info()
    arms = {
        name: {"joint_positions": [0.0] * 7, "gripper_position": [0.0] * width}
        for name in ("left", "right")
    }
    obs = {
        "robot_state": {"frame": "world", "arms": arms},
        "proprio": [0.4] * spec["dim"],
    }
    ctl = controller(spec, obs)
    assert ctl._row()[-8:].tolist() == [0.4] * 5 + [0] * 3
    assert all(len(grip) == width for _, grip in ctl.indices.values())


def test_rua_intermediate_step_restores_capture_and_refreshes_once(monkeypatch):
    world = object.__new__(module("ruabench")["RUABenchWorld"])
    world.final_info = None
    world.dim, world.steps = 8, 0
    world.capture = SimpleNamespace(value=True)
    world.arms = {
        "panda": SimpleNamespace(
            name="panda", arm_joint_names=range(7), gripper_max_width_m=0.08
        )
    }
    world._limits()
    state = {
        "joint_position": np.zeros((1, 7)),
        "gripper_width": np.zeros((1, 1)),
        "ee_world": [0, 0, 1, 1, 0, 0, 0],
    }
    raw = {"images": {}, "proprio": state, "instruction": ["pick"]}
    reads = []

    def step(payload):
        assert not world.capture.value
        return (
            raw,
            [0],
            [False],
            [False],
            {"success": [False], "score": [0], "chunk": {"executed_actions": [1]}},
        )

    def observe():
        assert world.capture.value
        reads.append(True)
        return {**raw, "images": {"external": object()}}

    world.env = SimpleNamespace(step=step, observe=observe)
    monkeypatch.setitem(
        world._observe.__globals__, "_snapshot", lambda obs: {"images": obs["images"]}
    )
    assert "images" not in world.step(np.zeros(8), render=False)[0]
    assert not reads and world.capture.value
    assert world.render() is world.render_snapshot()["images"]
    assert reads == [True]


@pytest.mark.parametrize(
    "name,cls,robot,count,dof",
    [
        ("libero", "LiberoWorld", None, 1, 7),
        ("robotwin", "RoboTwinWorld", None, 2, 6),
        ("mind2act", "Mind2ActWorld", None, 2, 6),
        ("robodojo", "RoboDojoWorld", None, 2, 6),
        ("robocasa", "KitchenWorld", None, 1, 7),
        ("robowild", "RoboWildWorld", "G1Dex3", 2, 7),
        ("robowild", "RoboWildWorld", "Aloha", 2, 6),
        ("robowild", "RoboWildWorld", "Dexmate", 2, 7),
        ("robowild", "RoboWildWorld", "franka_mobile", 1, 7),
    ],
)
def test_robot_contract(name, cls, robot, count, dof):
    m = module(name)
    world = object.__new__(m[cls])
    world.env = None
    if robot:
        world.robot_type = robot
        world.dim, world.description = m["ACTIONS"][robot]
    spec = world.action_space_info()
    assert spec["observation_spec"]["has_depth"]
    arms = spec["robot_spec"]["arms"]
    assert set(arms) == ({"arm"} if count == 1 else {"left", "right"})
    if name in ("libero", "robotwin", "robodojo", "robocasa"):
        measured = {
            side: {
                "joint_positions": [0] * dof,
                "gripper_position": arm["gripper"]["open"],
            }
            for side, arm in arms.items()
        }
        ctl = controller(spec, {"robot_state": {"frame": "world", "arms": measured}})
        ActionSpec.from_info(spec).validate(ctl._row().tolist())
    for arm in arms.values():
        assert arm["dof"] == dof and len(arm["tcp_offset"]) == 3
        assert arm["tcp_frame"] and arm["gripper"]
        if robot:
            z = {"Dexmate": 0.15, "Aloha": 0.135, "franka_mobile": 0.107, "G1Dex3": 0}
            assert arm["tcp_offset"] == [0, 0, z[robot]]


@pytest.mark.parametrize("existing", [None, "/upstream"])
def test_mobile_setup_uses_configured_asset_root(monkeypatch, existing):
    import os

    monkeypatch.setenv("ROBOWILD_ASSET_ROOT", "/benchmark")
    monkeypatch.setenv("ASSETS_DIR", existing or "")
    if existing is None:
        monkeypatch.delenv("ASSETS_DIR")

    def wrapper(**kwargs):
        assert kwargs["observation_depth"] and callable(kwargs["scene_cfg_hook"])
        assert os.environ["ASSETS_DIR"] == (existing or "/benchmark")
        return SimpleNamespace(
            configure_suite=lambda *args, **kwargs: None,
            _ensure_app_launched=lambda: None,
        )

    env = SimpleNamespace(IsaacLabEnvWrapper=wrapper, ROBOWILD_EXTENSION_KIT_ARGS="")
    monkeypatch.setitem(
        sys.modules, "robowild.bench.env", SimpleNamespace(isaaclab_env=env)
    )
    module("robowild")["make_world"]("01-01", "Dexmate", 100)


def test_mobile_robot_local_pose_and_quaternion_order(monkeypatch):
    class Tensor(np.ndarray):
        def cpu(self):
            return self

        def numpy(self):
            return np.asarray(self)

    arm = SimpleNamespace(name="left", palm_link="hand")
    contract = SimpleNamespace(arms=[arm], base_body="base")
    monkeypatch.setitem(
        sys.modules,
        "robowild.robots.embodiment",
        SimpleNamespace(embodiment_for=lambda name: contract),
    )
    monkeypatch.setitem(
        sys.modules,
        "robowild.utils.isaaclab_compat",
        SimpleNamespace(as_torch=lambda x: x.view(Tensor)),
    )
    cfg = SimpleNamespace(
        controlled_joint_names={"left": ["joint"]},
        gripper_joint_names={"left": ["finger"]},
    )
    robot = SimpleNamespace(
        joint_names=["finger", "joint"],
        joint_pos=np.tile([0.02, 0.4], (8, 1)),
        body_names=["base", "hand"],
        body_link_pose_w=np.zeros((8, 2, 7)),
    )
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=robot)}, cfg=SimpleNamespace(scene=cfg)
    )
    get_state = module("robowild")["_robot_state"]
    for lane in (0, 7):
        origin = np.array([lane, -lane, 0])
        robot.body_link_pose_w[lane] = [
            [*origin, 0, 0, 0, 1],
            [*(origin + [1, 2, 3]), 0, 1, 0, 0],
        ]
        state = get_state(env, "franka_mobile", lane, origin)
        assert state["base_pose"] == [0, 0, 0, 1, 0, 0, 0]
        assert state["arms"]["arm"] == {
            "ee_pose": [1, 2, 3, 0, 0, 1, 0],
            "joint_positions": [0.4],
            "gripper_position": [0.02],
        }


def test_deferred_mobile_camera_readback(monkeypatch):
    world = object.__new__(module("robowild")["RoboWildWorld"])
    scene = SimpleNamespace(sensors={})
    world.wrapper = SimpleNamespace(
        env=SimpleNamespace(unwrapped=SimpleNamespace(scene=scene)),
        _convert_obs=lambda obs: obs,
    )
    world.origins = np.zeros((8, 3))
    reads = []

    def capture(rgb, sensors, lane, origin):
        reads.append(lane)
        return {"images": rgb, "depths": {"head": np.ones((1, 1))}}

    monkeypatch.setitem(world.render_snapshot.__globals__, "_snapshot", capture)
    frame = {"head": object()}
    with world._capture(False):
        assert world.wrapper._convert_obs({"rgb_camera": frame, "policy": {}}) == {
            "policy": {}
        }
    assert not reads
    assert world.render() is frame
    assert "head" in world.render_snapshot()["depths"]
    assert reads == [0]


def test_bridge_keeps_grading_and_object_poses_private(tmp_path):
    hidden = {
        "success": True,
        "reward": 1,
        "raw_score": 100,
        "object_poses": [[1, 2, 3]],
    }
    obs = {
        "head": np.zeros((1, 2, 3), np.uint8),
        "depths": {"head": np.ones((1, 2), np.float32)},
        "cameras_meta": {"head": {"width": 2, **hidden}},
        "robot_state": {
            "frame": "world",
            "arms": {"arm": {"ee_pose": [0, 0, 0, 1, 0, 0, 0], **hidden}},
            **hidden,
        },
        "info": hidden,
        "state": hidden,
        "action_dim": 1,
        **hidden,
    }
    bridge = WarmWorldBridge(
        SimpleNamespace(), seed=1, observation=obs, workspace=tmp_path
    )
    state = bridge.handle("GET", "/state", {})
    snap = bridge.handle("POST", "/snapshot", {"camera": "head"})
    assert "depths" not in state and snap["depths"]["head"]["shape"] == [1, 2]
    for data in (state, snap):
        assert data["robot_state"]["arms"]["arm"] == {"ee_pose": [0, 0, 0, 1, 0, 0, 0]}
        assert data["cameras_meta"]["head"] == {"width": 2}
        assert not hidden.keys() & data.keys() and not data["info"]
