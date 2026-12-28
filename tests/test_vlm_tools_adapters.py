"""Native call boundaries, camera conventions and dispatch accounting without simulators."""

import importlib.util
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from chamber.rollout.adapters.worker import AdapterHandler
from chamber.rollout.geometry import inspect_depth
from chamber.rollout.wire import InvalidActionError

ROOT = Path(__file__).resolve().parents[1]
POSE = [0, 0, 0, 1, 0, 0, 0]
GOAL = {
    "position": [1.0, 2.0, 3.0],
    "quaternion": [1.0, 0.0, 0.0, 0.0],
    "gripper": 0.75,
}
DUAL = {"arms": {"left": GOAL, "right": dict(GOAL, gripper=0.25)}}


def module(name):
    return runpy.run_path(str(ROOT / name / "adapter.py"))


def instance(name, cls):
    return object.__new__(module(name)[cls])


def execute(world, name, args, limit=100):
    assert name in world.tool_capabilities()
    return list(world.execute_command(name, args, limit))


@pytest.mark.parametrize(
    "name", ["libero", "robocasa", "robotwin", "robodojo", "ruabench", "geniesim"]
)
def test_native_calibration_roundtrip(name, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / name))
    m = module(name)
    # Known GL camera at (1,2,3), identity orientation. Optical XYZ=(1,1,2).
    rgb = np.zeros((4, 6, 3), np.uint8)
    depth = np.full((4, 6), 2, np.float32)
    k = np.array([[2, 0, 3], [0, 2, 2], [0, 0, 1]], float)
    gl = np.eye(4)
    gl[:3, 3] = [1, 2, 3]
    optical = gl @ np.diag([1, -1, -1, 1])
    point = np.array([2.0, 1.0, 1.0, 1.0])
    pixel = k @ (np.linalg.inv(optical) @ point)[:3]
    u, v = (pixel[:2] / pixel[2]).astype(int).tolist()
    if name in ("libero", "robocasa"):
        w = object.__new__(m["LiberoWorld" if name == "libero" else "KitchenWorld"])
        w.flip = True
        w._dirty = False
        model = NS(
            stat=NS(extent=1),
            vis=NS(map=NS(znear=1, zfar=2)),
            camera_name2id=lambda name: 0,
            cam_fovy=[90],
        )
        data = NS(cam_xmat=[np.eye(3)], cam_xpos=[gl[:3, 3]])
        w.sim_env = NS(sim=NS(model=model, data=data))
        w.raw = {}
        for camera in m["CAMERAS"].values():
            w.raw[camera + "_image"] = rgb
            w.raw[camera + "_depth"] = np.ones((4, 6, 1))
        obs = w._camera_snapshot()
    elif name == "robotwin":
        w = object.__new__(m["RoboTwinWorld"])
        w.images = w.cameras = None
        w.root, w._obs_kwargs, w.include_depth = tmp_path, {}, True
        camera = NS(get_picture=lambda key: np.stack([depth, depth, -depth], axis=-1))
        rig = NS(
            static_camera_name=["head"],
            static_camera_list=[camera],
            collect_wrist_camera=False,
        )
        frame = {
            "rgb": rgb,
            "intrinsic_cv": k,
            "extrinsic_cv": np.linalg.inv(optical)[:3],
        }
        w.env = NS(cameras=rig, get_obs=lambda: {"observation": {"head": frame}})
        obs = w.render_snapshot()
        assert obs["cameras_meta"]["head"]["convention"] == "world_to_cam"
    elif name == "robodojo":
        origin = np.array([1, 0, 0])
        gl[:3, 3] += origin
        rig = NS(
            camera_names=[["head"]],
            get_camera_extrinsics=lambda i, lane: gl,
            get_camera_intrinsics=lambda i, lane: k,
        )
        obs = m["_snapshot"]({"head": {"color": rgb, "depth": depth}}, rig, 0, origin)
    elif name == "ruabench":
        obs = m["_snapshot"](
            {
                "images": {"head": {"rgb": rgb[None], "depth": depth[None]}},
                "calibration": {"head": ([1, 2, 3, 1, 0, 0, 0], 90)},
            }
        )
    else:
        monkeypatch.setitem(sys.modules, "cv2", NS())
        monkeypatch.setitem(
            sys.modules,
            "geniesim_benchmark.utils.generalization_utils",
            NS(apply_camera_image_augmentation=None),
        )
        base = np.eye(4)
        base[0, 3] = 1
        cal = {
            "available": True,
            "rgb_depth_aligned": True,
            "fx": 2,
            "fy": 2,
            "cx": 3,
            "cy": 2,
            "distortion": [0],
            "optical_to_frame": np.linalg.inv(base) @ optical,
        }
        obs = m["_cameras"](
            {
                "images": {"head": rgb},
                "depth": {"head": depth},
                "calibration": {"head": cal},
            },
            base,
            None,
            {},
        )
    for camera in obs["depths"]:
        reply = inspect_depth(obs, camera, u, v)
        assert reply["valid"]
        np.testing.assert_allclose(reply["world_xyz"], point[:3], atol=1e-6)


@pytest.mark.parametrize("mobile", [False, True])
def test_osc_feedback_bounds_hold_and_base(mobile):
    w = (
        instance("robocasa", "KitchenWorld")
        if mobile
        else instance("libero", "LiberoWorld")
    )
    controller = NS(
        create_action_vector=lambda cmd: np.r_[
            np.zeros(8), cmd["base"], cmd["base_mode"]
        ]
    )
    w.sim_env = NS(robots=[NS(composite_controller=controller)])
    w.env = NS(action_dim=12 if mobile else 7)
    arm = {"ee_pose": POSE, "gripper_position": [0.04, -0.04]}
    state = {"robot_state": {"arms": {"arm": arm}, "base_pose": [0, 0, 0, 1, 0, 0, 1]}}
    w._observe = lambda render: state
    rows = []

    def step(row, render):
        assert not render and np.max(abs(row)) <= 1
        rows.append(row)
        arm.update(ee_pose=[1, 0, 0, 1, 0, 0, 0], gripper_position=[0.01, -0.01])
        return state, 0, False, False, {}

    w.step = step
    execute(w, "move_eef", {"arms": {"arm": dict(GOAL, position=[1, 0, 0])}})
    assert len(rows) == 1 and rows[0][6] == 1
    np.testing.assert_allclose(
        rows[0][:3], [0, -1, 0] if mobile else [1, 0, 0], atol=1e-8
    )
    assert len(execute(w, "wait_steps", {"steps": 5}, 3)) == 3
    np.testing.assert_allclose(rows[-1][:7], 0, atol=1e-8)
    assert ("move_base" in w.tool_capabilities()) == mobile
    if mobile:
        execute(w, "move_base", {"dx": 0.1, "dy": 0, "dyaw": 0.1}, 1)
        np.testing.assert_allclose(rows[-1][7:], [0, 0.4, 0, 0.4, 1], atol=1e-8)


def dual_state():
    arm = {"ee_pose": POSE, "gripper_position": 0.5, "joint_positions": [0] * 6}
    return {"proprio": [0] * 14, "robot_state": {"arms": {"left": arm, "right": arm}}}


def test_robotwin_planner_and_raw_hold(tmp_path):
    w = instance("robotwin", "RoboTwinWorld")
    w.scene_plan = {"source": "raw"}
    calls = []
    w.root = tmp_path
    w.env = NS(
        take_action=lambda row, action_type: calls.append((action_type, row)),
        check_success=lambda: False,
        take_action_cnt=0,
        step_lim=100,
    )
    w._state = dual_state
    execute(w, "move_eef", DUAL)
    execute(w, "wait_steps", {"steps": 2})
    assert [k for k, _ in calls] == ["ee", "qpos", "qpos"]
    np.testing.assert_allclose(
        calls[0][1], [1, 2, 3, 1, 0, 0, 0, 0.25, 1, 2, 3, 1, 0, 0, 0, 0.75]
    )
    assert calls[1][1].shape == (14,)


@pytest.mark.parametrize("moving", ["left", "right"])
def test_robotwin_single_arm_empty_plan_uses_native_hold(tmp_path, moving):
    w = instance("robotwin", "RoboTwinWorld")
    w.root, w.scene_plan, w._state = tmp_path, {"source": "raw"}, dual_state
    motion = {"status": "Success", "position": np.ones((3, 6))}
    empty = {"status": "Success", "position": np.empty((0, 6))}
    calls = []

    def plan(side, pose):
        calls.append((side, pose.tolist()))
        return motion if side == moving else empty

    robot = NS(
        left_plan_path=lambda pose: plan("left", pose),
        right_plan_path=lambda pose: plan("right", pose),
    )
    original = vars(robot).copy()

    def take_action(row, action_type):
        assert action_type == "ee"
        left = robot.left_plan_path(row[:7])
        right = robot.right_plan_path(row[8:15])
        active, idle = (left, right) if moving == "left" else (right, left)
        assert active is motion
        # Native interpolation holds the joints for a non-successful plan.
        assert idle["status"] != "Success"
        w.env.take_action_cnt += 1

    w.env = NS(
        robot=robot,
        take_action=take_action,
        check_success=lambda: False,
        take_action_cnt=0,
        step_lim=100,
    )
    (transition,) = execute(w, "move_eef", {"arms": {moving: GOAL}})
    goal = GOAL["position"] + GOAL["quaternion"]
    assert calls == [
        ("left", goal if moving == "left" else POSE),
        ("right", goal if moving == "right" else POSE),
    ]
    assert transition[1:4] == (0.0, False, False) and w.env.take_action_cnt == 1
    assert vars(robot) == original
    assert empty["status"] == "Success"


@pytest.mark.parametrize("failed_arm", ["left", "right"])
def test_robotwin_toppra_failure_holds_only_failed_arm(tmp_path, failed_arm):
    w = instance("robotwin", "RoboTwinWorld")
    w.root, w.scene_plan, w._state = tmp_path, {"source": "raw"}, dual_state
    motion = {"status": "Success", "position": np.ones((3, 6))}
    calls = []

    def plan(side, pose):
        np.testing.assert_allclose(pose, GOAL["position"] + GOAL["quaternion"])
        calls.append(side)
        if side == failed_arm:
            raise RuntimeError("Fail to parameterize path")
        return motion

    robot = NS(
        left_plan_path=lambda pose: plan("left", pose),
        right_plan_path=lambda pose: plan("right", pose),
    )
    original = vars(robot).copy()

    def take_action(row, action_type):
        assert action_type == "ee"
        w.env.take_action_cnt += 1
        left = robot.left_plan_path(row[:7])
        right = robot.right_plan_path(pose=row[8:15])
        held, moving = (left, right) if failed_arm == "left" else (right, left)
        assert held == {"status": "Fail"} and moving is motion
        np.testing.assert_allclose(row[[7, 15]], [0.25, 0.75])

    w.env = NS(
        robot=robot,
        take_action=take_action,
        check_success=lambda: False,
        take_action_cnt=8,
        step_lim=100,
    )
    (transition,) = execute(w, "move_eef", DUAL)
    assert transition[1:4] == (0.0, False, False)
    assert calls == ["left", "right"] and w.env.take_action_cnt == 9
    assert vars(robot) == original


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("unrelated"),
        RuntimeError("Fail to parameterize path: CUDA error"),
        ValueError("Fail to parameterize path"),
    ],
)
def test_robotwin_ee_guard_propagates_other_planner_errors(error):
    guard = module("robotwin")["_ee_plan_guard"]

    def plan():
        raise error

    robot = NS(left_plan_path=plan, right_plan_path=plan)
    with pytest.raises(type(error)) as exc, guard(NS(robot=robot)):
        robot.right_plan_path()
    assert exc.value is error
    assert robot.left_plan_path is robot.right_plan_path is plan


def test_robotwin_ee_guard_restores_planners_on_unrelated_error(tmp_path):
    w = instance("robotwin", "RoboTwinWorld")
    w.root, w._state = tmp_path, dual_state
    failed = {"status": "Fail"}

    def plan(pose):
        return failed

    robot = NS(left_plan_path=plan, right_plan_path=plan)

    def take_action(row, action_type):
        assert robot.left_plan_path(row[:7]) is failed
        raise ZeroDivisionError("unrelated")

    w.env = NS(robot=robot, take_action=take_action)
    with pytest.raises(ZeroDivisionError, match="unrelated"):
        execute(w, "move_eef", {"arms": {"left": GOAL}})
    assert robot.left_plan_path is robot.right_plan_path is plan


def test_robotwin_move_eef_preserves_native_success_latch(tmp_path):
    w = instance("robotwin", "RoboTwinWorld")
    w.scene_plan = {"source": "raw"}
    w.root = tmp_path
    w._state = dual_state
    ticks = []

    def check_success():
        return ticks == [1, 2]

    def interpolate(row, action_type):
        assert action_type == "ee" and w.env.check_success is check_success
        for tick in (1, 2, 3):
            ticks.append(tick)
            if w.env.check_success():
                w.env.eval_success = True
                return

    w.env = NS(
        take_action=interpolate,
        check_success=check_success,
        eval_success=False,
        take_action_cnt=1,
        step_lim=1,
    )
    # Reproduce a blind session on adapters exposing the optional hook.
    if hasattr(w, "set_agent_session"):
        w.set_agent_session(True)
    (transition,) = execute(w, "move_eef", DUAL)
    assert ticks == [1, 2] and transition[1:4] == (1.0, True, False)
    ticks.clear()
    assert not check_success() and w.grade()["success"]
    for arm in w.action_space_info()["robot_spec"]["arms"].values():
        assert arm["tcp_frame"] == "ee" and arm["tcp_offset"] == [0.12, 0, 0]
        assert (
            "0.12 m" in arm["tcp_description"] and "local +X" in arm["tcp_description"]
        )


def test_dojo_only_suppresses_reset_noise_at_zero_home():
    w = instance("robodojo", "RoboDojoWorld")
    w.num_envs = 1
    state = {
        "left_arm_joint_state": np.array([3e-11, -1e-11, 0, 0, 0, 0]),
        "right_arm_joint_state": np.array([3e-11, 0, 0, 0, 0, 1e-6]),
        "left_ee_joint_state": [1e-11],
        "right_ee_joint_state": [1],
        "left_ee_pose": POSE,
        "right_ee_pose": POSE,
    }
    raw = {"state": state, "instruction": "test"}
    manager = NS(capture_manager=None, get_obs=lambda env_idx_list: [raw])
    w.env = NS(obs_manager=manager, take_action_cnt=[0])
    obs = w._observe(render=False)[0]
    assert obs["proprio"][:6] == [0] * 6
    assert obs["robot_state"]["arms"]["left"]["joint_positions"] == [0] * 6
    assert obs["proprio"][6] == 1e-11
    assert obs["proprio"][7:13] == state["right_arm_joint_state"].tolist()
    w.env.take_action_cnt[0] = 1
    assert w._observe(render=False)[0]["proprio"][0] == 3e-11


@pytest.fixture
def dojo():
    w = instance("robodojo", "RoboDojoWorld")
    w.num_envs = 1
    w.calls, w.solves = [], []
    w.progress, w.rejected, w.stop_at = 0.2, None, None
    w.joints = np.array([0.0] * 6 + [0.5] + [0.3] * 6 + [0.6])

    def solve_ik(*, robot, target_pose, env_idx):
        assert env_idx == 0
        w.solves.append((robot.arm_name, target_pose.tolist()))
        if robot.arm_name == w.rejected:
            return {"status": "Fail"}
        return {"status": "Success", "joint_value": np.ones(6)}

    def take_action(rows, env_idx_list):
        assert env_idx_list == [0]
        (row,) = rows
        w.calls.append(row)
        for side, offset in (("left", 0), ("right", 7)):
            joints = w.joints[offset : offset + 6]
            delta = row[side + "_arm_joint_state"] - joints
            joints += np.clip(delta, -w.progress, w.progress)
            w.joints[offset + 6] = row[side + "_ee_joint_state"][0]
        w.env.take_action_cnt[0] += 1
        w.env.end_flag[0] = w.env.take_action_cnt[0] == w.stop_at

    def observe(render):
        arms = {}
        for side, offset in (("left", 0), ("right", 7)):
            q = w.joints[offset]
            # Position arrives first. The final quaternion has the opposite sign.
            pose = GOAL["position"] + ([0, 1, 0, 0] if q < 0.99 else [-1, 0, 0, 0])
            arms[side] = {"ee_pose": pose, "gripper_position": w.joints[offset + 6]}
        return [{"proprio": w.joints.tolist(), "robot_state": {"arms": arms}}]

    robots = [NS(type="target", arm_name=side + "_arm") for side in ("right", "left")]
    robots.append(NS(type="support", arm_name="support_arm"))
    w.env = NS(
        robot_manager=NS(robot_list=robots, solve_ik=solve_ik),
        take_action_batch=take_action,
        unstable_envs=set(),
        end_flag=[False],
        success=[True],
        take_action_cnt=[0],
        step_lim=100,
    )
    w._observe = observe
    w.observations = observe(True)
    return w


def test_dojo_link6_ik_once_and_idle_partner(dojo):
    arms = dojo.action_space_info()["robot_spec"]["arms"]
    for side in ("left", "right"):
        assert arms[side]["tcp_frame"] == "ee"
        assert arms[side]["tcp_offset"] == [0.145, 0.0, 0.0]
    results = execute(dojo, "move_eef", {"arms": {"left": GOAL}})
    assert len(results) == dojo.env.take_action_cnt[0] == 5
    assert dojo.solves == [("left_arm", GOAL["position"] + GOAL["quaternion"])]
    for row in dojo.calls:
        np.testing.assert_allclose(row["right_arm_joint_state"], [0.3] * 6)
        np.testing.assert_allclose(row["left_arm_joint_state"], [1] * 6)
        assert row["left_ee_joint_state"].tolist() == [0.25]
        assert row["right_ee_joint_state"].tolist() == [0.6]
    execute(dojo, "wait_steps", {"steps": 2})
    assert len(dojo.calls) == 7 and len(dojo.solves) == 1
    np.testing.assert_allclose(dojo.calls[-1]["left_arm_joint_state"], [1] * 6)
    dojo.num_envs = 2
    assert not dojo.tool_capabilities()


@pytest.mark.parametrize(
    "progress,limit,remaining,expected",
    [(0.2, 100, 100, 5), (0.2, 2, 10, 2), (0.2, 10, 1, 1), (0.01, 99, 99, 20)],
)
def test_dojo_dual_budget(dojo, progress, limit, remaining, expected):
    dojo.progress = progress
    dojo.env.take_action_cnt[0] = 100 - remaining
    results = execute(dojo, "move_eef", DUAL, limit)
    assert len(results) == len(dojo.calls) == expected
    assert [s for s, _ in dojo.solves] == ["left_arm", "right_arm"]
    assert dojo.env.take_action_cnt == [100 - remaining + expected]
    assert all(not row[-1].get("ik_rejected") for row in results)
    assert results[-1][3] == (remaining == expected)
    if remaining == expected:
        assert not execute(dojo, "wait_steps", {"steps": 2})


def test_dojo_stall(dojo):
    dojo.progress = 0
    results = execute(dojo, "move_eef", DUAL)
    # Grippers update on the first tick, then three ticks without progress.
    assert len(results) == 4
    assert not results[-1][-1].get("ik_rejected")


@pytest.mark.parametrize(
    "name,args", [("move_eef", DUAL), ("wait_steps", {"steps": 8})]
)
def test_dojo_stops_at_native_termination(dojo, name, args):
    dojo.stop_at = 2
    results = execute(dojo, name, args)
    assert len(results) == 2 and results[-1][2]
    assert not execute(dojo, name, args)


def test_dojo_worker_bills_only_dispatched_actions(dojo):
    image = np.zeros((3, 4, 3), dtype=np.uint8)
    dojo.reset = lambda seed, options: dojo.observations[0]
    dojo.render_snapshot = lambda: {"images": {"agentview": image}}
    dojo.render = lambda: dojo.render_snapshot()["images"]
    worker = AdapterHandler(dojo, max_steps=7)
    worker.reset(0, {"_chamber_agent_session": True})
    tool = [{"_chamber_tool": "move_eef", "arguments": DUAL}]
    dojo.rejected = "right_arm"
    rejected = worker.step_chunk(tool)
    assert rejected["info"]["ik_rejected"] and rejected["applied_steps"] == 0
    dojo.rejected = None
    moved = worker.step_chunk(tool)
    assert moved["steps"] == moved["applied_steps"] == 5
    assert not moved["info"].get("ik_rejected")
    wait = [{"_chamber_tool": "wait_steps", "arguments": {"steps": 10}}]
    held = worker.step_chunk(wait)
    assert held["applied_steps"] == 2 and held["truncated"]
    assert worker.steps == dojo.env.take_action_cnt[0] == len(dojo.calls) == 7


def test_dojo_rejects_dual_atomically_before_any_physics(dojo):
    dojo.rejected = "right_arm"
    (result,) = execute(dojo, "move_eef", DUAL)
    assert result[-1] == {"ik_rejected": True, "applied_steps": 0}
    assert not dojo.calls and dojo.env.take_action_cnt == [0]
    assert not execute(dojo, "move_eef", DUAL, 0)
    assert len(dojo.solves) == 2


@pytest.mark.parametrize("dual", [False, True])
@pytest.mark.parametrize("dex", [False, True])
def test_rua_modes_and_hand_targets(dual, dex, monkeypatch):
    w = instance("ruabench", "RUABenchWorld")
    w.planner_python = sys.executable
    monkeypatch.setitem(
        w.execute_command.__globals__, "_require_planner", lambda _: None
    )
    # The single FR3 hand puts the thumb last, the dual ARX5 puts it first.
    names = ["index"] * 4 + ["middle"] * 4 + ["ring"] * 4 + ["pinky"] * 5
    names = ["thumb"] * 5 + names if dual else names + ["thumb"] * 5
    arm = NS(
        name="panda",
        gripper_max_width_m=None if dex else 0.08,
        hand_joint_names=[f"right_{name}_{i}" for i, name in enumerate(names)]
        if dex
        else [],
        arm_joint_names=range(7),
    )
    w.arms = dict.fromkeys(["right", "left"] if dual else ["panda"], arm)
    w.dim = (29 if dex else 8) * len(w.arms)
    w._limits()
    w.tool_grips = {}
    w.measured = {
        key: {"joint_positions": [0] * 7, "gripper_position": [0] * (22 if dex else 1)}
        for key in (["right", "left"] if dual else ["arm"])
    }
    sent = []

    def send(payload, render):
        sent.append(payload)
        return {}, 0, False, False, {"applied_steps": 1}

    w._send = send
    side = "left" if dual else "arm"

    def last():
        return sent[-1]["arms"][side] if dual else sent[-1]

    execute(w, "move_eef", DUAL if dual else {"arms": {"arm": GOAL}})
    ee = sent[0]["arms"][side] if dual else sent[0]
    assert ee["kind"] == "ee_abs" and ee["values"].shape == (1, 7)
    assert ("set_hand" in w.tool_capabilities()) == dex
    if dex:
        assert "hand_positions_rad" not in ee
        assert len(sent) == 2 and last()["kind"] == "hand_abs"
        assert last()["values"].shape == (1, 22)
        execute(w, "move_eef", DUAL if dual else {"arms": {"arm": GOAL}}, limit=1)
        assert len(sent) == 3 and last()["kind"] == "ee_abs"
        assert "hand_positions_rad" not in last()
        for preset in ("open", "pinch", "power_grasp", "point"):
            execute(w, "set_hand", {"arm": side, "preset": preset})
            assert last()["kind"] == "hand_abs"
            assert last()["values"].shape == (1, 22)
            if preset in ("point", "pinch"):
                selected = (
                    {"thumb", "index"} if preset == "pinch" else set(names) - {"index"}
                )
                np.testing.assert_allclose(
                    last()["values"][0], [n in selected for n in names]
                )
        execute(w, "set_hand", {"arm": side, "fingers": [0.3] * 22})
        np.testing.assert_allclose(last()["values"], 0.3)
    else:
        np.testing.assert_allclose(last()["gripper_width_m"], 0.02)
    execute(w, "wait_steps", {"steps": 2})
    assert last()["kind"] == "joint_abs"
    if dex:
        np.testing.assert_allclose(last()["hand_positions_rad"], 0.3)
    w.step(np.zeros(w.dim))
    assert "kind" not in last() and "_chamber_tool" not in sent[-1]
    assert w.action_space_info()["control_mode"] == "joint_abs"


def test_rua_planner_discovery(tmp_path, monkeypatch):
    options = module("ruabench")["_planner_options"]
    monkeypatch.delenv("RUABENCH_PLANNER_PYTHON", raising=False)
    monkeypatch.setenv("RUABENCH_ROOT", str(tmp_path))
    assert options() == {}
    python = tmp_path / ".venv-planner/bin/python"
    python.parent.mkdir(parents=True)
    python.touch()
    assert options() == {"planner_python": str(python), "enable_planner": True}
    monkeypatch.setenv("RUABENCH_PLANNER_PYTHON", "custom")
    assert options()["planner_python"] == "custom"


def test_rua_missing_planner_fails_before_motion():
    w = instance("ruabench", "RUABenchWorld")
    w.planner_python = None
    with pytest.raises(RuntimeError, match="scripts/install.sh planner"):
        w.tool_capabilities()
    with pytest.raises(RuntimeError, match="scripts/install.sh planner"):
        list(w.execute_command("move_eef", DUAL, 1))


def test_rua_planner_checks_the_separate_environment_once(monkeypatch):
    require = module("ruabench")["_require_planner"]
    calls = []
    monkeypatch.setattr("subprocess.run", lambda cmd, **kwargs: calls.append(cmd))
    require(sys.executable)
    require(sys.executable)
    assert calls == [[sys.executable, "-P", "-c", "import curobo"]]


@pytest.mark.parametrize("terminal", ["submit", "done", "timeout"])
def test_rua_counts_sdk_actions_and_finishes_once(terminal):
    w = instance("ruabench", "RUABenchWorld")
    w.capture = NS(value=True)
    w.mode = "offline"
    w._limits = lambda spec: None
    w._observe = lambda obs: obs
    finishes = []

    def step(payload):
        return (
            {},
            [0],
            [terminal == "done"],
            [terminal == "timeout"],
            {"success": [False], "score": [10], "chunk": {"executed_actions": [3]}},
        )

    def finish():
        finishes.append(True)
        return {}, [1], [True], [False], {"success": [True], "score": [90]}

    w.env = NS(
        step=step,
        finish=finish,
        action_spec={},
        reset=lambda seeds: ({}, {"seed": seeds}),
    )
    w.reset(1)
    result = w._send({}, False)
    assert result[-1] == {"success": terminal != "submit", "applied_steps": 3}
    assert len(finishes) == int(terminal != "submit")
    assert (
        w.grade()
        == w.grade()
        == {"success": True, "score": 90, "raw_score": 90, "reward": 1, "steps": 3}
    )
    assert len(finishes) == 1
    w.reset(2)
    assert w.grade()["steps"] == 0 and len(finishes) == 2


@pytest.mark.parametrize("terminal", ["done", "timeout"])
def test_rua_zero_action_terminal_is_frozen_until_reset(terminal, monkeypatch):
    w = instance("ruabench", "RUABenchWorld")
    w.capture = NS(value=True)
    w.mode, w.dim = "online_realtime", 8
    w.arms = {
        "panda": NS(name="panda", arm_joint_names=range(7), gripper_max_width_m=0.08)
    }
    w.measured = {"arm": {"joint_positions": [0] * 7, "gripper_position": [0.08]}}
    w._observe = lambda obs: obs
    calls = []

    def reply(operation):
        calls.append(operation)
        return (
            {"frame": "terminal"},
            [1],
            [terminal == "done"],
            [terminal == "timeout"],
            {"success": [True], "score": [100], "chunk": {"executed_actions": [0]}},
        )

    w.env = NS(
        step=lambda payload: reply("step"),
        finish=lambda: reply("finish"),
        reset=lambda seeds: ({}, {"seed": seeds}),
        action_spec={},
    )
    w.reset(1)
    (first,) = w.execute_command("wait_steps", {"steps": 20}, 20)
    again = w.step(np.zeros(8))
    (last,) = w.execute_command("wait_steps", {"steps": 20}, 20)
    assert first[0] == {"frame": "terminal"} and first[1] == 1
    assert again == last == (first[0], 0, *first[2:])
    assert first[2:4] == (terminal == "done", terminal == "timeout")
    assert first[-1] == {"applied_steps": 0, "success": True}
    assert w.grade()["steps"] == 0 and calls == ["step", "finish"]
    w.reset(2)
    w.step(np.zeros(8))
    assert calls == ["step", "finish"] * 2

    w.planner_python = sys.executable
    monkeypatch.setitem(
        w.tool_capabilities.__globals__, "_require_planner", lambda _: None
    )
    w.snapshot = {"images": {"agentview": np.zeros((3, 4, 3), dtype=np.uint8)}}
    worker = AdapterHandler(w, max_steps=5)
    worker.reset(3, {"_chamber_agent_session": True})
    tool = [{"_chamber_tool": "wait_steps", "arguments": {"steps": 3}}]
    action = [np.clip(np.zeros(8), w.low, w.high)]
    first, second = (tool, action) if terminal == "done" else (action, tool)
    a, b = worker.step_chunk(first), worker.step_chunk(second)
    assert a["applied_steps"] == b["applied_steps"] == w.steps == 0
    assert a["steps"] + b["steps"] == 4
    assert calls == ["step", "finish"] * 3


@pytest.mark.parametrize("elapsed", [None, np.nan, np.inf, -0.1])
@pytest.mark.parametrize("applied", [0, 1])
def test_rua_ik_rejection_with_unknown_advancement_is_fatal(elapsed, applied):
    w = instance("ruabench", "RUABenchWorld")
    w.capture, w.final_info, w.steps = NS(value=True), None, 0
    chunk = {"executed_actions": [applied]}
    if elapsed is not None:
        chunk["elapsed_sim_time_s"] = [elapsed]
    obs = {"ik_rejected": True, "frame": "fresh"}
    w.env = NS(step=lambda payload: (obs, [0], [False], [False], {"chunk": chunk}))
    reads = []
    w._observe = reads.append
    with pytest.raises(
        RuntimeError, match="IK rejection with unknown physics advancement"
    ) as error:
        w._send({}, False)
    assert not isinstance(error.value, InvalidActionError)
    assert reads == [obs] and w.steps == applied and w.capture.value


def test_rua_worker_injects_isolated_manual_environment(monkeypatch):
    m = module("ruabench")
    calls = []

    class SDK:
        def __init__(self, *, config, session):
            self.session = session

        def _handle_action_error(self, slot):
            calls.append(slot.actions.error_code)

    def worker(*args, environment_override, **kw):
        return environment_override(args[0], session="owner")

    monkeypatch.setitem(
        sys.modules, "ruabench.runner.environment", NS(RUABenchEnvironment=SDK)
    )
    monkeypatch.setitem(
        sys.modules,
        "ruabench.runner.parallel",
        NS(SharedReplies=object, environment_worker=worker),
    )
    original = SDK._handle_action_error
    env = m["_sensor_worker"]({}, "joint_abs", None, None, 1, render=NS(value=True))
    assert type(env) is not SDK and env.session == "owner"
    assert SDK._handle_action_error is original and not hasattr(SDK, "observe")
    actions = NS(error="fail", error_code="ik_no_solution")
    slot = NS(active=True, valid=True, actions=actions)
    env._handle_action_error(slot)
    env.pending_tool = "queued"
    actions.error_code = "infrastructure"
    env._handle_action_error(slot)
    assert calls == ["ik_no_solution", "infrastructure"]
    actions.error_code = "ik_no_solution"
    env._handle_action_error(slot)
    assert env.ik_rejected and actions.error is actions.error_code is None


def rua_single_arm(monkeypatch, *, dex=False):
    w = instance("ruabench", "RUABenchWorld")
    w.planner_python, w.final_info, w.steps = sys.executable, None, 0
    monkeypatch.setitem(
        w.execute_command.__globals__, "_require_planner", lambda _: None
    )
    w.capture = NS(value=True)
    w.tool_grips = {}
    w.arms = {
        "panda": NS(
            name="panda",
            arm_joint_names=range(7),
            gripper_max_width_m=None if dex else 0.08,
            hand_joint_names=range(22) if dex else [],
        )
    }
    w.dim = 29 if dex else 8
    w._limits()
    w.measured = {
        "arm": {
            "joint_positions": [0] * 7,
            "gripper_position": [0] * 22 if dex else [0.08],
        }
    }
    return w


def test_rua_pre_motion_ik_rejection_is_recoverable(monkeypatch):
    w = rua_single_arm(monkeypatch)
    w._observe = lambda obs: obs
    attempts = iter([0, 1])

    def step(payload):
        count = next(attempts)
        return (
            {"ik_rejected": not count},
            [0],
            [False],
            [False],
            {
                "chunk": {"executed_actions": [count], "elapsed_sim_time_s": [0]},
                "success": [False],
            },
        )

    w.env = NS(step=step)
    with pytest.raises(InvalidActionError, match="IK") as exc:
        execute(w, "move_eef", {"arms": {"arm": GOAL}})
    assert exc.value.applied_steps == w.steps == 0
    assert w.capture.value and not w.tool_grips
    execute(w, "wait_steps", {"steps": 1})
    assert w.steps == 1


@pytest.mark.parametrize("elapsed,applied", [(0.05, 0), (0, 1), (0.05, 1)])
@pytest.mark.parametrize(
    "dex,rejected_kind", [(False, "ee_abs"), (True, "ee_abs"), (True, "hand_abs")]
)
def test_rua_advanced_ik_rejection_returns_fresh_step(
    monkeypatch, elapsed, applied, dex, rejected_kind
):
    w = rua_single_arm(monkeypatch, dex=dex)
    previous = np.asarray(w.measured["arm"]["gripper_position"])
    w.tool_grips["arm"] = previous
    calls = []

    def step(payload):
        calls.append(payload["kind"])
        rejected = calls[-1] == rejected_kind
        obs = {
            "ik_rejected": rejected,
            "images": {
                "head": {
                    "rgb": np.full((1, 2, 2, 3), len(calls), np.uint8),
                    "depth": np.ones((1, 2, 2)),
                }
            },
            "calibration": {"head": (POSE, 90)},
            "proprio": {
                "joint_position": np.full((1, 7), len(calls)),
                "hand_joint_position" if dex else "gripper_width": previous[None],
                "ee_world": POSE,
            },
            "instruction": ["move"],
        }
        info = {
            "success": [False],
            "chunk": {
                "executed_actions": [applied if rejected else 1],
                "elapsed_sim_time_s": [elapsed],
            },
        }
        return obs, [0.25], [False], [False], info

    w.env = NS(step=step)
    results = execute(w, "move_eef", {"arms": {"arm": GOAL}})
    assert calls == (
        ["ee_abs", "hand_abs"] if rejected_kind == "hand_abs" else ["ee_abs"]
    )
    assert len(results) == len(calls)
    obs, reward, done, timeout, info = results[-1]
    assert (reward, done, timeout) == (0.25, False, False)
    assert info["ik_rejected"] is True and info["success"] is False
    assert info["applied_steps"] == applied
    assert info["elapsed_sim_time_s"] == float(elapsed)
    assert w.steps == len(calls) - 1 + applied and w.capture.value
    assert w.tool_grips["arm"] is previous
    assert w.measured["arm"]["joint_positions"] == [len(calls)] * 7
    assert np.all(obs["images"]["head"] == len(calls))
    np.testing.assert_array_equal(w.render()["head"], obs["images"]["head"])


def test_rua_sdk_base_conversion_and_mode_restore(monkeypatch):
    m = module("ruabench")

    class Pose:
        def __init__(self, position_m, orientation_wxyz):
            self.position_m = position_m
            self.orientation_wxyz = orientation_wxyz

        def relative_to(self, base):
            return Pose(self.position_m - base.position_m, self.orientation_wxyz)

    monkeypatch.setitem(sys.modules, "ruabench.core.types", NS(Pose=Pose))
    monkeypatch.setitem(
        sys.modules, "omegaconf", NS(OmegaConf=NS(to_container=lambda x, resolve: x))
    )
    robot = NS(
        description=lambda: {
            "base_pose": {"position_m": [1, 0, 0], "orientation_wxyz": POSE[3:]}
        }
    )
    slot = NS(world=NS(robots={"panda": robot}), actions=NS(ik=None))
    env = NS(
        slots=[slot],
        action_mode="joint_abs",
        _start_action_ik=lambda *a: "native",
        config=NS(environment=NS(robot=NS(motion={}))),
    )

    def submit(payload):
        assert env.action_mode == "ee_abs" and "kind" not in payload
        assert slot.actions.ik == "native"
        np.testing.assert_allclose(payload["values"][0, 0], [-1, 0, 0, 1, 0, 0, 0])

    m["_tool_chunk"](
        env, {"kind": "ee_abs", "values": np.array([[POSE]], float)}, submit
    )
    assert env.action_mode == "joint_abs"


def load_genie(monkeypatch, name):
    monkeypatch.syspath_prepend(str(ROOT / "geniesim"))
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "geniesim" / (name + ".py")
    )
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, m)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize(
    "key", ["camera_drop_frame", "camera_noise", "camera_occlusion"]
)
def test_genie_augmentation_withholds_geometry_and_reuses_masks(monkeypatch, key):
    adapter = load_genie(monkeypatch, "adapter")
    monkeypatch.setitem(sys.modules, "cv2", NS())
    caches = []

    def blackout(cache, images, config):
        caches.append(cache.setdefault("mask", object()))
        return {"head": np.zeros_like(images["head"])}

    monkeypatch.setitem(
        sys.modules,
        "geniesim_benchmark.utils.generalization_utils",
        NS(apply_camera_image_augmentation=blackout),
    )
    config = {key: {"enable": True}}
    raw = {
        "images": {"head": np.ones((2, 3, 3), np.uint8)},
        "depth": {"head": np.ones((2, 3))},
    }
    cache = {}
    for episode_cache in (cache, cache, {}):
        obs = adapter._cameras(raw, np.eye(4), config, episode_cache)
        assert not obs["images"]["head"].any()
        assert obs["depths"] == obs["cameras_meta"] == {}
        assert inspect_depth(obs, "head", 1, 0)["world_xyz"] is None
    assert caches[0] is caches[1] and caches[1] is not caches[2]
    assert not adapter._augmented({key: {"enable": False}})
    assert not adapter._augmented({"camera_position": {"enable": True}})


@pytest.mark.parametrize("engine", ["isaac", "mujoco", "libuipc", "newton"])
def test_genie_native_ik_and_one_dispatch_per_tool(monkeypatch, engine):
    adapter = load_genie(monkeypatch, "adapter")
    load_genie(monkeypatch, "wuji_physics")
    load_genie(monkeypatch, "wuji_render")
    wuji = load_genie(monkeypatch, "wuji")
    rows = []
    solver = NS(base_transform=lambda: np.eye(4))

    def convert(native, left, right, joints, frame, transform):
        assert native is solver and frame == "base_link"
        np.testing.assert_allclose(transform, np.eye(4))
        np.testing.assert_allclose(left, [[0, 2, 3, 0, 0, 0, 1]])
        assert len(joints) == 14
        return np.full((1, 14), 0.2)

    prefix = "geniesim_benchmark."
    mock = NS(eef_poses_to_joints=convert)
    monkeypatch.setitem(sys.modules, prefix + "utils.eef_control", mock)
    monkeypatch.setitem(
        sys.modules, prefix + "utils.hard_ik", NS(IKConvergenceError=RuntimeError)
    )
    if engine == "isaac":
        w = object.__new__(adapter.World)
        w.spec = wuji.action_spec()
        w.spec["fields"].append({"name": "chassis", "size": 3})
        w.spec["dim"] += 3
        env = NS(
            policy_dispatch_count=0,
            set_policy_step_info=lambda **kw: None,
            ikfk_solver=solver,
        )
        w.bench = NS(env=env)
        w.arm_base = np.eye(4)
        w._run = lambda fn, *args: fn(*args)

        def step(row, render):
            rows.append(row)
            return {}, 0, False, False, {"success": False}

        w._step = step

        def dispatches():
            return env.policy_dispatch_count
    else:
        w = object.__new__(wuji.WujiWorld)
        w.engine = wuji.ENGINES[engine]
        w.solver = None
        w.dispatches = 0
        w.sim = NS(
            advance=rows.append,
            done=False,
            score=lambda: {"reward": 0, "success": False},
            env=NS(model=None, data=None, arm_q=[], action_bounds=[]),
            m=NS(robot_usda="cloth"),
        )
        w._observe = dict
        monkeypatch.setitem(
            sys.modules,
            prefix + "backends.mujoco.rubik.kinematics",
            NS(NativeIKFKSolver=lambda *args: solver),
        )

        def shared(*args, robot_usd_path):
            assert robot_usd_path == ("cloth" if engine == "libuipc" else "wok")
            return solver

        monkeypatch.setitem(
            sys.modules, prefix + "utils.ikfk_utils", NS(get_shared_ikfk_solver=shared)
        )
        monkeypatch.setitem(
            sys.modules,
            prefix + "utils.usd_ik",
            NS(runtime_robot_usd_path=lambda model: "wok"),
        )

        def dispatches():
            return w.dispatches

    w.tool_base = w.arm_pose = [1, 0, 0, 1, 0, 0, 0]
    w.tool_arms = {
        key: {"joint_positions": [0] * 7, "ee_pose": POSE} for key in ["left", "right"]
    }
    w.tool_positions = [0] * w.action_space_info()["dim"]

    def send(name, args, limit=100):
        n = dispatches()
        before = len(rows)
        (result,) = execute(w, name, args, limit)
        assert (
            dispatches() == n + 1 and result[-1]["applied_steps"] == len(rows) - before
        )

    mock.eef_poses_to_joints = lambda *args: np.ones((1, 14))
    send("move_eef", DUAL, limit=1)
    np.testing.assert_allclose(rows[-1][:7], 0.05)
    np.testing.assert_allclose(w.tool_positions[:7], 0.05)
    mock.eef_poses_to_joints = convert
    send("move_eef", DUAL)
    assert len(rows) > 1
    np.testing.assert_allclose(rows[-1][:7], 0.2)
    send("set_hand", {"arm": "left", "preset": "pinch"})
    for preset in ("power_grasp", "open", "point"):
        send("set_hand", {"arm": "right", "preset": preset})
    send("set_hand", {"arm": "left", "fingers": [0.7] * 20})
    last = rows[-1].copy()
    send("wait_steps", {"steps": 10}, 3)
    for row in rows[-3:]:
        np.testing.assert_allclose(row, last)
    assert ("move_base" in w.tool_capabilities()) == (engine == "isaac")
    if engine == "isaac":
        send("move_base", {"dx": 0.3, "dy": 0, "dyaw": 0.2})
        np.testing.assert_allclose(rows[-1][-3:], [0.3, 0, 0.2])
        send("wait_steps", {"steps": 2})
        np.testing.assert_allclose(rows[-1][-3:], 0)
    before = dispatches()

    def reject(*a):
        raise RuntimeError("IK failed")

    mock.eef_poses_to_joints = reject
    with pytest.raises(InvalidActionError):
        execute(w, "move_eef", DUAL)
    assert dispatches() == before
