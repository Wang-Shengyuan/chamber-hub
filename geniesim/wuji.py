"""Synchronous G2 Wuji worlds. Physics owns the clock, Kit only renders snapshots."""

import os
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from multiprocessing import Pipe
from pathlib import Path

import numpy as np
from wuji_physics import Cloth, Cube, Wok, verdict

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
            },
            "tcp_frame": "ee",
            "tcp_offset": [0, 0, 0],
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


class Renderer:
    """Keep Kit's USD libraries and process-wide shutdown out of the solver."""

    def __init__(self, directory):
        self.pipe, child = Pipe()
        with child:
            self.process = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).with_name("wuji_render.py")),
                    str(child.fileno()),
                ],
                pass_fds=(child.fileno(),),
                cwd=directory,
                stdin=subprocess.DEVNULL,
                stdout=sys.stderr,
            )

    def render(self, snapshot):
        self.pipe.send(snapshot)
        if not self.pipe.poll(600):
            raise TimeoutError("Wuji RTX snapshot timed out")
        return self.pipe.recv()

    def close(self):
        self.pipe.close()
        try:
            self.process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()


class WujiWorld:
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

    def reset(self, seed, options=None):
        self.close()
        with ExitStack() as resources:
            directory = Path(resources.enter_context(tempfile.TemporaryDirectory()))
            self.sim = self.engine()
            resources.callback(self.sim.close)
            self.sim.reset(self.config, seed % 10, directory, self.assets, self.ros)
            self.started = time.monotonic()
            self.dispatches = 0
            self.renderer = Renderer(directory)
            resources.callback(self.renderer.close)
            result = self._observe()
            self.resources = resources.pop_all()
            return result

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
                break
        return (
            self._observe() if render else {},
            score["reward"],
            self.sim.done,
            False,
            {"success": score["success"], "applied_steps": count},
        )

    def grade(self):
        report = self.sim.evaluate(self.dispatches, time.monotonic() - self.started)
        scores = report["result"]["scores"]
        progress = float(np.mean([item["score"] for item in scores["STEPS"]]))
        return verdict(scores["E2E"], progress)

    def close(self):
        self.resources.close()
