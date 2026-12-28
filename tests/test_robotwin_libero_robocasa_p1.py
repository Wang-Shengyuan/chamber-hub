"""Sensor, planning and camera contracts without simulator dependencies."""

import runpy
import tomllib
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from chamber.rollout.adapters.worker import AdapterHandler

ROOT = Path(__file__).resolve().parents[1]
POSE = [0.2, 0.1, 0.9, 1, 0, 0, 0]
GOAL = {"position": POSE[:3], "quaternion": POSE[3:]}


def adapter(name):
    return runpy.run_path(str(ROOT / name / "adapter.py"))


@pytest.fixture
def twin(tmp_path):
    world = object.__new__(adapter("robotwin")["RoboTwinWorld"])
    world.root, world.scene_plan = tmp_path, {"source": "raw"}
    robot = NS()
    world.calls = []
    for side, opening in (("left", 0.0), ("right", 0.75)):
        # Mimic and base are interleaved with unrelated articulation joints.
        joints = [object() for _ in range(4)]
        entity = NS(
            get_active_joints=lambda j=joints: j,
            get_qpos=lambda: np.array([4, 0.021, 5, 0.019]),
        )
        setattr(robot, f"{side}_entity", entity)
        setattr(robot, f"{side}_gripper", [(joints[3], 1, 0), (joints[1], 1, 0)])
        setattr(robot, f"get_{side}_ee_pose", lambda: POSE)
        setattr(
            robot, f"get_{side}_arm_real_jointState", lambda g=opening: [0.1] * 6 + [g]
        )
        setattr(robot, f"get_{side}_arm_jointState", lambda g=opening: [0.3] * 6 + [g])
        setattr(
            robot,
            f"{side}_plan_path",
            lambda p: {"status": "Success", "position": np.ones((2, 6))},
        )

    def take(row, action_type):
        world.calls.append(row.copy())
        world.env.take_action_cnt += 1
        if action_type == "ee":
            robot.left_plan_path(row[:7])
            robot.right_plan_path(row[8:15])

    world.env = NS(
        robot=robot,
        take_action=take,
        check_success=lambda: False,
        take_action_cnt=0,
        step_lim=20,
    )
    world.reset = lambda **kwargs: world._observe()
    world.render_snapshot = lambda: {"images": {"head": np.zeros((2, 2, 3), np.uint8)}}
    return world


def test_fingers_are_measured_but_omitted_grips_and_wait_use_drive_commands(twin):
    obs = twin._state()
    left = obs["robot_state"]["arms"]["left"]
    assert left["gripper_position"] == [0.019, 0.021]
    assert left["gripper_command"] == 0
    assert obs["proprio"] == [0.1] * 6 + [0] + [0.1] * 6 + [0.75]
    (move,) = twin.execute_command("move_eef", {"arms": {"right": GOAL}}, 1)
    assert move[-1]["receipt"]["planning"]["left"] == {
        "requested": False,
        "status": "held",
    }
    assert twin.calls[0][[7, 15]].tolist() == [0, 0.75]
    assert len(list(twin.execute_command("wait_steps", {"steps": 3}, 2))) == 2
    for row in twin.calls[1:]:
        np.testing.assert_equal(row, [0.3] * 6 + [0] + [0.3] * 6 + [0.75])


@pytest.mark.parametrize(
    "native,status",
    [
        ("IK Failed! Cannot find valid solution.", "ik_failed"),
        ("RRTConnect Failed. Approximate solution", "rrt_failed"),
        ("Fail", "planning_failed"),
        ("Success", "empty_path"),
        ("Fail to parameterize path", "toppra_failed"),
    ],
)
@pytest.mark.parametrize("requested", [True, False])
def test_per_arm_receipt_survives_worker_refresh(twin, native, status, requested):
    def plan(pose):
        if native == "Fail to parameterize path":
            raise RuntimeError(native)
        return {"status": native, "position": np.empty((0, 6))}

    twin.env.robot.right_plan_path = plan
    worker = AdapterHandler(twin, max_steps=3)
    worker.reset(0, {"_chamber_agent_session": True})
    arms = {"left": GOAL}
    if requested:
        arms["right"] = GOAL
    result = worker.step_chunk(
        [{"_chamber_tool": "move_eef", "arguments": {"arms": arms}}]
    )
    assert result["applied_steps"] == 1
    info = result["info"]
    assert info["receipt"]["planning"] == {
        "left": {"requested": True, "status": "success"},
        "right": {
            "requested": requested,
            "status": status if requested or native != "Success" else "held",
        },
    }
    assert bool(info.get("ik_rejected")) == (requested and status == "ik_failed")
    wait = worker.step_chunk(
        [{"_chamber_tool": "wait_steps", "arguments": {"steps": 1}}]
    )
    assert "receipt" not in wait["info"] and "ik_rejected" not in wait["info"]


def test_bottle_goals_are_visible_and_match_generator():
    root = ROOT / "robotwin"
    tasks = runpy.run_path(str(root / "generate_tasks.py"))["TASKS"]
    for task, terms in (
        ("pick_dual_bottles", ("front center", "apart", "above")),
        ("adjust_bottle", ("upright", "side", "above")),
    ):
        folder = root / "tasks" / ("robotwin-" + task.replace("_", "-"))
        text = (folder / "instruction.md").read_text().strip()
        assert all(term in text for term in terms)
        assert tasks[task] == (400, text)
        assert (
            tomllib.loads((folder / "task.toml").read_text())["task"]["description"]
            == text
        )


def test_libero_pose_uses_site_position_and_unrotated_hand_orientation():
    world = object.__new__(adapter("libero")["LiberoWorld"])
    world.raw = {
        "robot0_eef_pos": np.array([1, 2, 3.097]),
        "robot0_eef_quat": np.array([0.6, 0, 0, 0.8]),
        "robot0_gripper_qpos": np.array([0.02, -0.02]),
    }
    world.sim_env = NS(
        robots=[NS(_ref_joint_pos_indexes=[0])], sim=NS(data=NS(qpos=np.zeros(1)))
    )
    arm = world._observe(False)["robot_state"]["arms"]["arm"]
    assert arm["ee_pose"] == [1, 2, 3.097, 0.8, 0.6, 0, 0]
    spec = world.action_space_info()["robot_spec"]["arms"]["arm"]
    assert spec["tcp_offset"] == [0, 0, 0]
    assert all(
        t in spec["tcp_description"] for t in ("97 mm", "hand", "+Z", "+Y", "-Y")
    )


@pytest.mark.parametrize(
    "name,cls", [("libero", "LiberoWorld"), ("robocasa", "KitchenWorld")]
)
def test_robosuite_intrinsics_on_odd_nonsquare_images(name, cls):
    module = adapter(name)
    world = object.__new__(module[cls])
    world._dirty, world.flip, world.raw = False, True, {}
    h, w = 5, 9
    for cam in module["CAMERAS"].values():
        world.raw[cam + "_image"] = np.zeros((h, w, 3), np.uint8)
        world.raw[cam + "_depth"] = np.zeros((h, w, 1))
    model = NS(
        stat=NS(extent=1),
        vis=NS(map=NS(znear=1, zfar=2)),
        camera_name2id=lambda _: 0,
        cam_fovy=[90],
    )
    data = NS(cam_xmat=[np.eye(3)], cam_xpos=[np.zeros(3)])
    world.sim_env = NS(sim=NS(model=model, data=data))
    for meta in world._camera_snapshot()["cameras_meta"].values():
        # robosuite get_camera_intrinsic_matrix projects the optical axis
        # to (4.5, 2.5). Pixel-center indexing would instead give (4, 2).
        k = np.asarray(meta["intrinsics"])
        np.testing.assert_allclose(k @ [0, 0, 1], [4.5, 2.5, 1])
        np.testing.assert_allclose(k @ [0.4, -0.2, 1], [5.5, 2, 1])
