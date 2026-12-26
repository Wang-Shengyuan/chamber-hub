"""Single-lane RoboLab-120 world for Isaac Sim 5.1 / Isaac Lab 2.3.2."""

import os
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

CAMERAS = ("over_shoulder_left_camera", "wrist_cam")


def _launch(scratch):
    # Load torch's OpenMP runtime before Kit exhausts the static TLS block.
    import cv2  # noqa: F401 - RoboLab requires OpenCV before Isaac Lab
    import torch
    from isaaclab.app import AppLauncher

    torch.cuda.init()
    gpu = os.environ.get("CHAMBER_GPU_INDEX", "0").split(",")[0]
    flags = os.environ.get("ROBOLAB_KIT_ARGS", "")
    if "--portable-root" not in flags:
        flags += f" --portable-root {scratch / 'kit'}"
    if "--/renderer/activeGpu=" not in flags:
        flags += f" --/renderer/activeGpu={gpu}"
    flags += (
        " --/renderer/multiGpu/enabled=false"
        " --/renderer/gpuEnumeration/glInterop/enabled=false"
        " --/app/hydraEngine/waitIdle=true"
        " --/app/updateOrder/checkForHydraRenderComplete=1000"
        " --/crashreporter/enabled=false --/crashreporter/uploadDumps=false"
    )
    with patch.object(sys, "argv", sys.argv[:1]):
        return AppLauncher(
            headless=True,
            enable_cameras=True,
            multi_gpu=False,
            device="cuda:0",
            kit_args=flags,
        ).app


def _environment(task_id, scratch):
    sys.path.insert(0, str(Path(os.environ["ROBOLAB_ROOT"]).resolve()))
    from robolab.constants import set_output_dir
    from robolab.core.environments.config import parse_env_cfg
    from robolab.core.environments.runtime import create_env
    from robolab.registrations.droid.auto_env_registrations_jointpos import (
        auto_register_droid_envs,
    )

    set_output_dir(str(scratch / "output"))
    auto_register_droid_envs(task=task_id)
    cfg = parse_env_cfg(task_id, num_envs=1, seed=0, use_fabric=True)
    # Read both channels from each native tiled sensor on demand. The video
    # viewport and image observation terms would force reads on skipped steps.
    cfg.observations.image_obs = None
    cfg.observations.viewport_cam = None
    cfg.scene.egocentric_mirrored_camera = None
    for name in CAMERAS:
        sensor = getattr(cfg.scene, name)
        sensor.data_types = ["rgb", "distance_to_image_plane"]
        sensor.update_latest_camera_pose = True
    # Keep the official predicate state machine without collecting demos.
    for name in vars(cfg.recorders):
        if name.startswith("record_") and name != "record_subtask_completion":
            setattr(cfg.recorders, name, None)
    env, _ = create_env(cfg, instruction_type="default")
    env.recorder_manager.set_flush_interval(0)
    return env


def _snapshot(sensors, origin):
    from scipy.spatial.transform import Rotation

    images, depths, metadata = {}, {}, {}
    for name in CAMERAS:
        data = sensors[name].data
        rgb = data.output["rgb"][0, ..., :3].cpu().numpy()
        h, w = rgb.shape[:2]
        images[name] = np.ascontiguousarray(rgb)
        z = data.output["distance_to_image_plane"][0].cpu().numpy().reshape(h, w)
        depths[name] = np.where(np.isfinite(z) & (z > 0), z, 0).astype(
            np.float32, copy=False
        )
        # Isaac Lab 2 uses WXYZ. ROS optical axes already match OpenCV.
        pose = np.eye(4)
        pose[:3, 3] = data.pos_w[0].cpu().numpy() - origin
        pose[:3, :3] = Rotation.from_quat(
            np.roll(data.quat_w_ros[0].tolist(), -1)
        ).as_matrix()
        metadata[name] = {
            "width": w,
            "height": h,
            "intrinsics": data.intrinsic_matrices[0].tolist(),
            "extrinsics": pose.tolist(),
            "convention": "cam_to_world",
            "axes": "opencv",
        }
    return {"images": images, "depths": depths, "cameras_meta": metadata}


def _spec(low, high):
    fields = [
        {
            "name": "arm",
            "size": 7,
            "unit": "rad",
            "mode": "absolute",
            "low": low[:7].tolist(),
            "high": high[:7].tolist(),
        },
        {
            "name": "gripper",
            "size": 1,
            "unit": "normalized",
            "mode": "absolute",
            "low": 0,
            "high": 1,
            "description": "Close above 0.5, otherwise open",
        },
    ]
    arm = {
        "dof": 7,
        "gripper": {"open": 0, "close": 1},
        "tcp_frame": "ee",
        "tcp_offset": [0, 0, 0.1628],
    }
    return {
        "dim": 8,
        "low": low.tolist(),
        "high": high.tolist(),
        "fields": fields,
        "description": "Seven absolute Panda joint angles (rad), then Robotiq closure",
        "control_mode": "joint_abs",
        "frame": "joint",
        "rotation_rep": "joint_angles",
        "scale": 1.0,
        "robot_spec": {"arms": {"arm": arm}},
        "observation_spec": {
            "cameras": list(CAMERAS),
            "control_hz": 15,
            "has_depth": True,
            "proprio_fields": fields,
        },
    }


def _grade(result, progress, steps):
    success = bool(result["success"])
    score = float(progress["score"])
    return {
        "success": success,
        "reward": 1.0 if success else score,
        "raw_score": score,
        "steps": steps,
    }


class RoboLabWorld:
    fast_exit = True

    def __init__(self, task_id):
        self.work = tempfile.TemporaryDirectory(prefix="robolab-")
        scratch = Path(self.work.name)
        self.app = _launch(scratch)
        self.env = _environment(task_id, scratch)
        self.origin = self.env.scene.env_origins[0].cpu().numpy()
        robot = self.env.scene["robot"]
        indices = [robot.joint_names.index(f"panda_joint{i}") for i in range(1, 8)]
        limits = robot.data.joint_pos_limits[0, indices].cpu().numpy()
        self.low, self.high = np.vstack([limits, [0, 1]]).T
        self.instruction = self.env.cfg.instruction["default"].strip()

    def action_space_info(self):
        return _spec(self.low, self.high)

    def reset(self, seed=0, options=None):
        self.env.reset_eval_state()
        # Match robolab.eval.episode's double reset before the first command.
        self.env.reset(seed=int(seed))
        obs, _ = self.env.reset()
        self.steps = 0
        self.verdict = {"success": False, "reward": 0.0, "raw_score": 0.0, "steps": 0}
        self.env.sim.render()
        return self._observe(obs, True)

    def _observe(self, obs, render):
        self.snapshot = None
        self.pending_render = not render
        state = obs["proprio_obs"]
        joints = state["arm_joint_pos"][0].tolist()
        grip = float(state["gripper_pos"][0, 0])
        frames = self.env.scene["frames"].data
        idx = frames.target_frame_names.index("eef_frame")
        xyz = frames.target_pos_w[0, idx].cpu().numpy() - self.origin
        arm = {
            "joint_positions": joints,
            "gripper_position": grip,
            "ee_pose": [*xyz.tolist(), *frames.target_quat_w[0, idx].tolist()],
        }
        return dict(
            instruction=self.instruction,
            proprio=[*joints, grip],
            robot_state={"frame": "world", "arms": {"arm": arm}},
            **(self.render_snapshot() if render else {}),
        )

    def render_snapshot(self):
        if self.snapshot is None:
            if self.pending_render:
                self.env.sim.render()
                self.pending_render = False
            self.snapshot = _snapshot(self.env.scene.sensors, self.origin)
        return self.snapshot.copy()

    def render(self):
        return self.render_snapshot()["images"]

    def step(self, action, render=True):
        import torch
        from robolab.core.logging.results import get_current_subtask_info

        command = np.asarray(action, dtype=float)
        if command.shape != (8,) or not np.isfinite(command).all():
            raise ValueError("Expected seven finite joint angles and one closure")
        targets = torch.as_tensor(
            np.clip(command, self.low, self.high),
            dtype=torch.float32,
            device=self.env.device,
        )
        # The lazy tiled sensors are invalidated by scene.update on every tick.
        # Suppress only Kit rendering, leaving physics and recorders untouched.
        with (
            nullcontext()
            if render
            else patch.object(self.env.sim, "render", lambda: None)
        ):
            obs, _, _, timeout, _ = self.env.step(targets[None])
        self.steps += 1
        result = self.env.get_env_results()[0]
        self.verdict = _grade(result, get_current_subtask_info(self.env), self.steps)
        # RoboLab discards first-two-tick artifacts and freezes true terminals.
        finished = result["success"] is not None
        truncated = finished and bool(timeout[0]) and not self.verdict["success"]
        return (
            self._observe(obs, render),
            self.verdict["reward"],
            finished and not truncated,
            truncated,
            {"success": self.verdict["success"]},
        )

    def grade(self):
        return self.verdict.copy()

    def close(self):
        self.env.close()
        self.work.cleanup()


def make_world(task_id: str):
    return RoboLabWorld(task_id)
