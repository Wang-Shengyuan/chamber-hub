"""Synchronous G2 Wuji worlds. Physics owns the clock, Kit only renders snapshots."""

import os
import sys
import tempfile
import time
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path

import numpy as np
from adapter import (
    WUJI_FEEDBACK,
    ToolControl,
    _preserve_rng,
    _tcp_spec,
    _transform,
    native_verdict,
)
from wuji_physics import Cloth, Cube, Wok
from wuji_render import Renderer, start_kit

ENGINES = {"libuipc": Cloth, "newton": Wok, "mujoco": Cube}
CAMERAS = ("head", "left_hand", "right_hand")
SIDES = ("left", "right")
# Chamber groups by side. The three native drivers group the arms first.
NATIVE_ORDER = np.r_[0:7, 27:34, 7:27, 34:54]
CHAMBER_ORDER = np.argsort(NATIVE_ORDER)


def configure(root, assets):
    # Use the source packages directly, including in assembly/Kit subprocesses.
    ros = root / "source/geniesim_ros/src/ros_ws/src"
    paths = [
        *ros.glob("genie_sim_*"),
        ros / "genie_sim_render/scripts",
        Path(__file__).parent,
        assets.parent,
        *(root / "source").glob("*/src"),
    ]
    sys.path[:0] = [str(p) for p in paths]
    os.environ.update(
        SIM_ASSETS=str(assets),
        PYTHONPATH=os.pathsep.join(
            [*map(str, paths), os.environ.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep),
    )
    return ros


def action_spec():
    fields = []
    arms = {}
    for side in SIDES:
        arms[side] = {
            "dof": 7,
            "gripper": {
                "dof": 20,
                "open": [0.0] * 20,
                "close": [1.0, 0.0, 1.0, 1.0] * 5,
                "description": WUJI_FEEDBACK,
            },
            **_tcp_spec("G2_crsB_wuji", side),
        }
        for group, size in (("arm", 7), ("gripper", 20)):
            fields.append(
                {
                    "name": f"{side}_{group}",
                    "size": size,
                    "unit": "rad",
                    "description": (
                        f"{side} arm joints 1–7"
                        if group == "arm"
                        else f"{side} thumb, index, middle, ring, pinky (joints 1–4 each)"
                    ),
                    "mode": "absolute",
                    "low": -np.pi,
                    "high": np.pi,
                }
            )
    return {
        "dim": 54,
        "low": -np.pi,
        "high": np.pi,
        "fields": fields,
        "frame": "joint",
        "control_mode": "joint_abs",
        "rotation_rep": "joint_angles",
        "scale": 1.0,
        "robot_spec": {"model": "G2_crsB_wuji", "arms": arms},
        "observation_spec": {
            "cameras": list(CAMERAS),
            "has_depth": True,
            "proprio_fields": fields,
        },
    }


class WujiWorld(ToolControl):
    fast_exit = True
    app = None
    final_verdict = None

    @_preserve_rng()
    def __init__(self, config_name, backend, root, assets):
        self.engine = ENGINES[backend]
        self.assets = assets
        self.ros = configure(root, assets)
        self.config = (
            root
            / "source/geniesim_benchmark/src/geniesim_benchmark/config"
            / f"{config_name}.yaml"
        )
        self.resources = ExitStack()

    def action_space_info(self):
        return action_spec()

    @_preserve_rng()
    def reset(self, seed, options=None):
        self.final_verdict = None
        self.solver = None
        self.resources.close()
        if self.app is None:
            self.app = start_kit()
        with ExitStack() as resources:
            directory = Path(resources.enter_context(tempfile.TemporaryDirectory()))
            self.sim = self.engine()
            resources.callback(self.sim.close)
            layout_index = seed % 10
            self.sim.reset(self.config, layout_index, directory, self.assets, self.ros)
            self.started = time.monotonic()
            self.dispatches = 0
            self.renderer = Renderer(self.app)
            resources.callback(self.renderer.close)
            result = self._observe()
            result["info"] = {"layout_index": layout_index}
            self.resources = resources.pop_all()
            return result

    def _ik(self):
        if self.solver is None:
            if self.engine is Cube:
                from geniesim_benchmark.backends.mujoco.rubik.kinematics import (
                    NativeIKFKSolver,
                )

                env = self.sim.env
                self.solver = NativeIKFKSolver(
                    env.model, env.data, env.arm_q, env.action_bounds[:14]
                )
            else:
                from geniesim_benchmark.utils.ikfk_utils import get_shared_ikfk_solver
                from geniesim_benchmark.utils.usd_ik import runtime_robot_usd_path

                model = "G2_crsB_wuji"
                path = (
                    self.sim.m.robot_usda
                    if self.engine is Cloth
                    else runtime_robot_usd_path(model)
                )
                self.solver = get_shared_ikfk_solver(
                    [], [], [], model, "hard", robot_usd_path=str(path)
                )
        if self.engine is Cube:
            return self.solver, self.solver.base_transform()
        base = _transform(self.tool_base[:3], self.tool_base[3:])
        arm = _transform(self.arm_pose[:3], self.arm_pose[3:])
        return self.solver, np.linalg.inv(base) @ arm

    def _observe(self):
        joints, snapshot = self.sim.snapshot()
        view = self.renderer.render(snapshot)
        poses = view.pop("poses")
        proprio = np.asarray(joints, dtype=float)[CHAMBER_ORDER].tolist()
        arms = {}
        for i, side in enumerate(SIDES):
            arm = proprio[i * 27 : i * 27 + 7]
            hand = proprio[i * 27 + 7 : (i + 1) * 27]
            arms[side] = {
                "joint_positions": arm,
                "gripper_position": hand,
                "ee_pose": poses[side],
            }
        self.tool_positions = proprio
        self.tool_arms, self.tool_base = arms, poses["base"]
        self.arm_pose = poses.get("arm_base")
        return dict(
            instruction=self.sim.instruction,
            proprio=proprio,
            robot_state={"frame": "world", "base_pose": poses["base"], "arms": arms},
            **view,
        )

    def step(self, action, render=True):
        return self._chunk([action], render, False)

    def step_chunk(self, actions, stop_on_success=False):
        return self._chunk(actions, True, stop_on_success)

    def _chunk(self, actions, render, stop_on_success):
        rows = np.asarray(actions, dtype=float)
        if (
            rows.ndim != 2
            or rows.shape[1] != 54
            or not len(rows)
            or not np.isfinite(rows).all()
        ):
            raise ValueError("Expected a nonempty chunk of 54 finite joint targets")
        self.dispatches += 1
        for count, row in enumerate(rows, 1):
            self.sim.advance(row[NATIVE_ORDER])
            score = self.sim.score()
            if self.sim.done or (stop_on_success and score["success"]):
                self.final_verdict = self._evaluate()
                break
        return (
            self._observe() if render else {},
            score["reward"],
            self.sim.done,
            False,
            {"success": score["success"], "applied_steps": count},
        )

    def _evaluate(self):
        report = self.sim.evaluate(self.dispatches, time.monotonic() - self.started)
        return native_verdict(
            report["result"],
            report.get("policy_dispatch_count", self.dispatches),
            valid=report.get("valid"),
        )

    def grade(self):
        if self.final_verdict is None:
            self.final_verdict = self._evaluate()
        return deepcopy(self.final_verdict)

    def close(self):
        try:
            self.resources.close()
        finally:
            if self.app is not None:
                self.app.close()
                self.app = None
