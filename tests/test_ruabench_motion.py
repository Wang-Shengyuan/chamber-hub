"""Offline regression tests for the RUABench manual SDK motion boundary."""

import runpy
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

ADAPTER = runpy.run_path(str(Path(__file__).parents[1] / "ruabench/adapter.py"))
WORLD = ADAPTER["RUABenchWorld"]
GOAL = {"position": [0.2, 0, 0], "quaternion": [1, 0, 0, 0], "gripper": 0.75}


def world(monkeypatch, model="panda"):
    w = WORLD.__new__(WORLD)
    w.planner_python = None
    monkeypatch.setitem(
        w.execute_command.__globals__, "_require_planner", lambda _: None
    )
    dex = "sharpa" in model
    dual = model.startswith("arx5")
    arm = NS(
        name=model,
        gripper_max_width_m=None if dex else 0.08,
        hand_joint_names=[f"right_index_{i}" for i in range(22)] if dex else [],
        arm_joint_names=range(6 if dual else 7),
    )
    w.arms = dict.fromkeys(["right", "left"] if dual else ["robot"], arm)
    w._limits()
    w.dim = len(w.low)
    w.steps, w.final_info, w.capture = 0, None, NS(value=True)
    w.measured = {
        name: {
            "ee_pose": [0, 0, 0, 1, 0, 0, 0],
            "joint_positions": [0.0] * len(arm.arm_joint_names),
            "gripper_position": [0.0] * 22 if dex else [0.08],
        }
        for name in (w.arms if dual else ["arm"])
    }
    return w


def simulate(w, update):
    sent = []

    def step(payload):
        sent.append(payload)
        bodies = payload.get("arms", {"arm": payload})
        targets = {
            side: [0.4] * len(w.measured[side]["joint_positions"])
            if body["kind"] == "ee_abs"
            else body["values"][0].tolist()
            for side, body in bodies.items()
        }
        obs = {"arm_targets": targets, "proprio": {}}
        done = bool(update(len(sent), obs))
        count = int(not obs.get("ik_rejected"))
        chunk = {"executed_actions": [count], "elapsed_sim_time_s": [count * 0.05]}
        return obs, [0.0], [done], [False], {"chunk": chunk, "success": [False]}

    w.env = NS(
        step=step, finish=lambda: ({}, [0], [True], [False], {"success": [False]})
    )
    w._observe = lambda obs: {"robot_state": {"arms": w.measured}}
    return sent


@pytest.mark.parametrize(
    "model,local,rotated",
    [
        ("panda", [0, 0, 0.103345], [0.103345, 0, 0]),
        ("arx5", [0.145, 0, 0], [0, 0, -0.145]),
    ],
)
def test_local_offset_and_unshifted_world_target(monkeypatch, model, local, rotated):
    w = world(monkeypatch, model)
    side = next(iter(w.measured))
    spec = w.action_space_info()["robot_spec"]["arms"][side]
    assert spec["tcp_frame"] == "ee" and spec["tcp_offset"] == local
    rotation = Rotation.from_euler("y", 90, degrees=True)
    offset = rotation.apply(spec["tcp_offset"])
    np.testing.assert_allclose(offset, rotated, atol=1e-12)
    pos = np.subtract([0.3, 0.2, 0.4], offset)
    quat = np.roll(rotation.as_quat(), 1).tolist()
    goal = {"position": pos.tolist(), "quaternion": quat}
    sent = simulate(w, lambda *_: None)
    list(w.execute_command("move_eef", {"arms": {side: goal}}, 1))
    body = sent[0]["arms"][side] if model == "arx5" else sent[0]
    np.testing.assert_allclose(body["values"][0], [*pos, *quat])


def test_single_ik_until_both_arms_and_orientation_converge(monkeypatch):
    w = world(monkeypatch, "arx5")

    def update(i, obs):
        for side in w.measured:
            angle = 0.03 if side == "left" and i < 4 else 0.0
            x = 0.196 if i < 3 else 0.198
            w.measured[side]["ee_pose"] = [
                x,
                0,
                0,
                -np.cos(angle / 2),
                np.sin(angle / 2),
                0,
                0,
            ]

    sent = simulate(w, update)
    results = list(
        w.execute_command("move_eef", {"arms": dict.fromkeys(w.arms, GOAL)}, 20)
    )
    assert len(results) == w.steps == 4
    assert results[2][-1]["arms"]["right"]["reached"]
    assert not results[2][-1]["arms"]["left"]["reached"]
    for payload in sent[1:]:
        for body in payload["arms"].values():
            assert body["kind"] == "joint_abs"
            np.testing.assert_allclose(body["values"], 0.4)
            np.testing.assert_allclose(body["gripper_width_m"], 0.02)


@pytest.mark.parametrize(
    "limit,steps,done,progress,expected",
    [
        (2, None, False, True, 2),
        (90, 3, False, True, 3),
        (90, None, True, True, 1),
        (90, None, False, False, 6),
        (90, None, False, True, ADAPTER["MOVE_TICKS"]),
    ],
)
def test_bounded_ticks(monkeypatch, limit, steps, done, progress, expected):
    w = world(monkeypatch)

    def update(i, obs):
        if progress:
            w.measured["arm"]["ee_pose"][0] = i * 0.001
            w.measured["arm"]["joint_positions"][0] = i * 0.001
        return done

    sent = simulate(w, update)
    args = {"arms": {"arm": GOAL}}
    if steps is not None:
        args["steps"] = steps
    results = list(w.execute_command("move_eef", args, limit))
    assert len(sent) == w.steps == len(results) == expected
    assert not results[-1][-1]["arms"]["arm"]["reached"]


def test_rejected_move_preserves_previous_targets_and_wait_budget(monkeypatch):
    w = world(monkeypatch)

    def update(i, obs):
        if i == 2:
            obs.update(ik_rejected=True, arm_targets={"arm": [1] * 7})

    sent = simulate(w, update)
    list(w.execute_command("move_eef", {"arms": {"arm": GOAL}}, 1))
    far = dict(GOAL, position=[99, 0, 0], gripper=0)
    (rejected,) = w.execute_command("move_eef", {"arms": {"arm": far}}, 10)
    assert rejected[-1]["ik_rejected"] and rejected[-1]["applied_steps"] == 0
    assert w.steps == 1
    list(w.execute_command("wait_steps", {"steps": 10}, 3))
    assert w.steps == 4 and len(sent) == 5
    for body in sent[2:]:
        np.testing.assert_allclose(body["values"], 0.4)
        np.testing.assert_allclose(body["gripper_width_m"], 0.02)


@pytest.mark.parametrize(
    "model,frame", [("arx5_sharpa_right", "Wrist"), ("fr3_sharpa", "Palm")]
)
def test_sharpa_reports_fingers_separately_and_keeps_ik(monkeypatch, model, frame):
    w = world(monkeypatch, model)
    side = next(iter(w.measured))
    spec = w.action_space_info()["robot_spec"]["arms"][side]
    assert "tcp_offset" not in spec and frame in spec["ee_frame"]
    state = {
        "joint_position": np.zeros((1, spec["dof"])),
        "hand_joint_position": np.zeros((1, 22)),
        "ee_world": w.measured[side]["ee_pose"],
    }
    obs = w._observe(
        {
            "images": {},
            "instruction": ["pick"],
            "proprio": dict.fromkeys(w.arms, state) if len(w.arms) > 1 else state,
        }
    )
    assert frame in obs["instruction"] and "Fingertip" in obs["instruction"]
    sent = simulate(w, lambda *_: None)
    first, second = w.execute_command("move_eef", {"arms": {side: GOAL}}, 2)
    assert not first[-1]["hands"][side]["applied"]
    assert second[-1]["hands"][side]["applied"]
    assert not second[-1]["arms"][side]["reached"]
    assert second[-1]["hands"][side]["measured_rad"] == [0] * 22
    list(w.execute_command("set_hand", {"arm": side, "preset": "open"}, 1))
    list(w.execute_command("wait_steps", {"steps": 1}, 1))
    for i, payload in enumerate(sent[1:]):
        body = payload["arms"][side] if "arms" in payload else payload
        assert body["kind"] == "joint_abs"
        np.testing.assert_allclose(body["values"], 0.4)
        np.testing.assert_allclose(body["hand_positions_rad"], 0.75 if i == 0 else 0)


@pytest.mark.parametrize("reject", [True, False])
def test_ik_preparation_does_not_dispatch_or_tick_on_rejection(reject):
    owner = ADAPTER["_ManualTools"]()
    owner.pending_tool = "request"
    owner.stop = NS(wait=lambda _: False)
    owner._iterator = iter(["physics"])
    actions = NS(error=None, pending=None)
    slot = NS(actions=actions, active=True, valid=True, world_state={})

    def prepare(state):
        actions.pending = "ik"

    def update(state, *, control_boundary):
        assert not control_boundary
        actions.pending = None
        if reject:
            actions.error, actions.error_code = "unreachable", "ik_no_solution"

    actions._prepare, actions.update = prepare, update
    owner._prepare_ik(slot)
    assert owner.ik_rejected == reject
    if reject:
        assert next(owner._iterator) is None
        assert actions.error is actions.error_code is None
    assert next(owner._iterator) == "physics"


def test_wrist_detour_is_not_a_stall_while_joints_are_advancing(monkeypatch):
    w = world(monkeypatch)

    def update(i, obs):
        state = w.measured["arm"]
        state["ee_pose"][0] = -0.01 * i if i < 9 else 0.2
        state["joint_positions"][0] = 0.04 * i

    simulate(w, update)
    results = list(w.execute_command("move_eef", {"arms": {"arm": GOAL}}, 50))
    assert len(results) == 9 and results[-1][-1]["arms"]["arm"]["reached"]


def test_wait_after_joint_control_and_reset(monkeypatch):
    w = world(monkeypatch)
    sent = []
    w._send = lambda payload, render: (
        sent.append(payload),
        0,
        False,
        False,
        {"applied_steps": 1},
    )
    w.step([0.25, 0, 0, -2, 0, 0, 0, 0.03])
    list(w.execute_command("wait_steps", {"steps": 1}, 1))
    np.testing.assert_allclose(sent[1]["values"], sent[0]["values"])
    np.testing.assert_allclose(sent[1]["gripper_width_m"], 0.03)
    w.env = NS(reset=lambda seeds: ({}, {"seed": seeds}), action_spec={})
    w.mode = "offline"
    w._observe = lambda obs: obs
    w.reset()
    list(w.execute_command("wait_steps", {"steps": 1}, 1))
    assert sent[-1]["values"][0, 0] == 0
    np.testing.assert_allclose(sent[-1]["gripper_width_m"], 0.08)


def test_sharpa_budget_does_not_claim_unexecuted_fingers(monkeypatch):
    w = world(monkeypatch, "fr3_sharpa")
    spec = w.action_space_info()["robot_spec"]["arms"]["arm"]
    assert "Palm" in spec["tcp_description"]
    w.measured["arm"]["ee_pose"][:3] = GOAL["position"]
    sent = simulate(w, lambda *_: None)
    (result,) = w.execute_command("move_eef", {"arms": {"arm": GOAL}}, 1)
    assert len(sent) == 1 and not w.tool_grips
    assert result[-1]["arms"]["arm"]["reached"]
    assert result[-1]["hands"]["arm"] == {"applied": False}
    receipt = result[-1]["receipt"]
    assert receipt["arm"]["arm"]["reached"] is True
    assert receipt["arm"]["arm"]["stalled"] is False
    assert receipt["hand"]["arm"] == {"applied": False}


def test_no_parallel_gripper_offset_on_shears(monkeypatch):
    w = world(monkeypatch, "arx5_harvest_shears")
    spec = w.action_space_info()["robot_spec"]["arms"]["left"]
    assert "tcp_offset" not in spec and "shears" in spec["ee_frame"]


def test_dual_rejection_cannot_commit_either_arm_or_gripper(monkeypatch):
    w = world(monkeypatch, "arx5")
    w.arm_targets = {side: [0.1] * 6 for side in w.arms}
    w.tool_grips = {side: [0.05] for side in w.arms}
    sent = simulate(w, lambda i, obs: obs.update(ik_rejected=True))
    goals = {"left": dict(GOAL, position=[5, 0, 0]), "right": GOAL}
    (result,) = w.execute_command("move_eef", {"arms": goals}, 60)
    assert len(sent) == 1 and result[-1]["ik_rejected"]
    assert (
        w.steps == result[-1]["applied_steps"] == result[-1]["elapsed_sim_time_s"] == 0
    )
    for side in w.arms:
        assert w.arm_targets[side] == [0.1] * 6
        assert w.tool_grips[side] == [0.05]


def test_planner_errors_are_not_reported_as_unreachable():
    owner = ADAPTER["_ManualTools"]()
    owner.pending_tool = "tool"
    actions = NS(
        _prepare=lambda _: None,
        pending="ik",
        update=lambda *a, **kw: None,
        error="planner timeout",
        error_code="infrastructure",
    )
    slot = NS(actions=actions, world_state={}, active=True, valid=True)
    with pytest.raises(RuntimeError, match="planner timeout"):
        owner._prepare_ik(slot)
    assert not owner.ik_rejected
