"""One native RoboWild task and one Kit application per Chamber worker."""

import os
import sys
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

ARM = "EE delta xyz ×0.05 m, axis-angle ×0.25 rad, closure [-1 open,1 closed]"
BASE = "absolute odometry x,y ×10 m, yaw ×pi rad"
# BFM runs ten 20 ms frames per command plus five lookahead frames.
ACTIONS = {
    "Dexmate": (
        23,
        f"Left then right {ARM}, torso delta x,z ×0.05 m, pitch ×0.25 rad, {BASE}, head ×pi rad",
    ),
    "Aloha": (17, f"Front left then front right {ARM}, {BASE}"),
    "franka_mobile": (11, f"{ARM}, lift [-1 bottom,1 top], {BASE}"),
    "G1Dex3": (
        1 + 15 * 14 * 7 + 14,
        "ScaleBFM mode [-1..1 → 0..7], 15 frames of 14 xyz ×10 m + WXYZ, L/R Dex3 each 7 ×pi rad",
    ),
}


def _native_action(robot, action):
    """Map Chamber's single [-1,1] interval to the mixed-unit native terms."""
    a = np.clip(action, -1, 1)
    if robot == "G1Dex3":
        a[0] = round((float(a[0]) + 1) * 3.5)
        poses = a[1:-14].reshape(15, 14, 7)
        poses[..., :3] *= 10
        # An unspecified orientation means identity, not a zero quaternion.
        poses[..., 3][~poses[..., 3:].any(axis=-1)] = 1
        a[-14:] *= np.pi
        return a
    for start in [0] if robot == "franka_mobile" else [0, 7]:
        a[start : start + 3] *= 0.05
        a[start + 3 : start + 6] *= 0.25
        a[start + 6] = (a[start + 6] + 1) / 2
    if robot == "Dexmate":
        a[14:17] *= (0.05, 0.05, 0.25)
        a[-3:] *= np.pi
    elif robot == "franka_mobile":
        a[7] = (a[7] + 1) * 0.17
    base = 17 if robot == "Dexmate" else len(a) - 3
    a[base : base + 3] *= (10, 10, np.pi)
    return a


def _track_cameras(scene):
    from isaaclab.sensors import CameraCfg

    for camera in vars(scene).values():
        if isinstance(camera, CameraCfg):
            camera.update_latest_camera_pose = True


def _snapshot(rgb, sensors, lane, origin):
    from scipy.spatial.transform import Rotation

    images, depths, metadata = {}, {}, {}
    for name, frame in rgb.items():
        pixels = frame[lane, ..., :3]
        if hasattr(pixels, "cpu"):
            pixels = pixels.cpu().numpy()
        images[name] = np.ascontiguousarray(pixels, dtype=np.uint8)
        h, w = images[name].shape[:2]
        data = sensors[name].data
        z = (
            data.output["distance_to_image_plane"]
            .torch[lane]
            .cpu()
            .numpy()
            .reshape(h, w)
        )
        depths[name] = np.where(np.isfinite(z) & (z > 0), z, 0).astype(
            np.float32, copy=False
        )
        # Isaac Lab 3 exposes Warp quaternions in xyzw. ROS optical axes
        # already point right, down and forward.
        pose = np.eye(4)
        pose[:3, 3] = data.pos_w.torch[lane].cpu().numpy() - origin
        pose[:3, :3] = Rotation.from_quat(
            data.quat_w_ros.torch[lane].cpu().numpy()
        ).as_matrix()
        metadata[name] = {
            "width": w,
            "height": h,
            "intrinsics": data.intrinsic_matrices.torch[lane].tolist(),
            "extrinsics": pose.tolist(),
            "convention": "cam_to_world",
            "axes": "opencv",
        }
    return {"images": images, "depths": depths, "cameras_meta": metadata}


def _robot_state(env, robot_type, lane, origin):
    from robowild.robots.embodiment import embodiment_for
    from robowild.utils.isaaclab_compat import as_torch

    robot = env.scene["robot"].data
    contract = embodiment_for(robot_type)
    if robot_type == "G1Dex3":
        from robowild.robots.g1 import G1_ARM_JOINT_NAMES, G1_DEX3_HAND_JOINT_NAMES

        joints, grippers = G1_ARM_JOINT_NAMES, G1_DEX3_HAND_JOINT_NAMES
    else:
        joints = env.cfg.scene.controlled_joint_names
        grippers = env.cfg.scene.gripper_joint_names
    q = as_torch(robot.joint_pos)[lane].cpu().numpy()
    links = as_torch(robot.body_link_pose_w)[lane].cpu().numpy()

    def positions(names):
        return [float(q[robot.joint_names.index(name)]) for name in names]

    def pose(link):
        p = links[robot.body_names.index(link)]
        return np.r_[p[:3] - origin, p[6], p[3:6]].tolist()

    arms = {}
    for arm in contract.arms:
        arms[arm.name if len(contract.arms) > 1 else "arm"] = {
            "joint_positions": positions(joints[arm.name]),
            "gripper_position": positions(grippers[arm.name]),
            "ee_pose": pose(arm.palm_link),
        }
    return {"frame": "world", "base_pose": pose(contract.base_body), "arms": arms}


class RoboWildWorld:
    def __init__(self, task_id, robot_type, max_steps, num_envs=1):
        # The benchmark runner names this path ROBOWILD_ASSET_ROOT.
        if root := os.environ.get("ROBOWILD_ASSET_ROOT"):
            os.environ.setdefault("ASSETS_DIR", root)
        from robowild.bench.env import isaaclab_env

        self.num_envs = num_envs
        self.robot_type = robot_type
        self.dim, self.description = ACTIONS[robot_type]
        self.wrapper = isaaclab_env.IsaacLabEnvWrapper(
            num_envs=num_envs,
            robot_type=robot_type,
            control_mode="bfm" if robot_type == "G1Dex3" else "ik",
            device="cuda:0",
            max_steps=max_steps,
            recording_per_lane=True,
            observation_depth=True,
            scene_cfg_hook=_track_cameras,
        )
        self.wrapper.configure_suite("robowild", task_ids=[task_id])
        # Launch before reset so Kit startup belongs to Chamber's worker boot.
        # Keep Chamber's --config out of Kit and retain RoboWild's extensions.
        flags = (
            isaaclab_env.ROBOWILD_EXTENSION_KIT_ARGS
            + " --/renderer/multiGpu/enabled=false"
            + " --/renderer/gpuEnumeration/glInterop/enabled=false"
            + " --/crashreporter/enabled=false --/crashreporter/uploadDumps=false"
        )
        flags += " " + os.getenv("ROBOWILD_KIT_ARGS", "")
        with (
            patch.object(sys, "argv", sys.argv[:1]),
            patch.object(isaaclab_env, "ROBOWILD_EXTENSION_KIT_ARGS", flags),
        ):
            self.wrapper._ensure_app_launched()

    def action_space_info(self):
        fields = []

        def add(name, size, mode, desc):
            fields.append(
                {
                    "name": name,
                    "size": size,
                    "mode": mode,
                    "unit": "normalized",
                    "low": -1.0,
                    "high": 1.0,
                    "description": desc,
                }
            )

        robot = self.robot_type
        if robot == "G1Dex3":
            add("mode", 1, "selector", "Round (x + 1) × 3.5 to mode 0–7")
            add(
                "poses",
                15 * 14 * 7,
                "absolute",
                "15 frames × 14 poses, each xyz ×10 m then quaternion WXYZ",
            )
            for side in ("left", "right"):
                add(f"{side}_hand", 7, "absolute", "Dex3 joints ×π rad")
        else:
            arms = {
                "Dexmate": ("left", "right"),
                "Aloha": ("front_left", "front_right"),
                "franka_mobile": ("arm",),
            }
            for side in arms[robot]:
                add(f"{side}_xyz", 3, "delta", "End-effector xyz ×0.05 m")
                add(f"{side}_rotation", 3, "delta", "Axis-angle ×0.25 rad")
                add(f"{side}_gripper", 1, "closure", "-1 open, +1 closed")
            if robot == "Dexmate":
                add("torso_xz", 2, "delta", "Torso x,z ×0.05 m")
                add("torso_pitch", 1, "delta", "Pitch ×0.25 rad")
            if robot == "franka_mobile":
                add("lift", 1, "absolute", "Height (x + 1) ×0.17 m")
            add("base_xy", 2, "absolute", "Odometry x,y ×10 m")
            add("base_yaw", 1, "absolute", "Yaw ×π rad")
            if robot == "Dexmate":
                add("head", 3, "absolute", "Head joints ×π rad")
        names = ("arm",) if robot == "franka_mobile" else ("left", "right")
        # Upstream IK body offsets measured from the palm link in ee_pose.
        tcp_z = {"Dexmate": 0.15, "Aloha": 0.135, "franka_mobile": 0.107, "G1Dex3": 0}
        specs = {
            name: {
                "dof": 6 if robot == "Aloha" else 7,
                "gripper": {
                    "hand_type": "Dex3",
                    "dof": 7,
                    "open": [0.0] * 7,
                    # The upstream power grasp is mirrored between hands.
                    "close": [
                        angle / np.pi * (1 if name == "left" else -1)
                        for angle in (0.0, 0.838, 1.396, -1.257, -1.396, -1.257, -1.396)
                    ],
                }
                if robot == "G1Dex3"
                else {"open": -1, "close": 1},
                "tcp_frame": "ee",
                "tcp_offset": [0, 0, tcp_z[robot]],
            }
            for name in names
        }
        return {
            "dim": self.dim,
            "robot_spec": {"arms": specs, "mobile_base": True},
            "observation_spec": {"has_depth": True},
            "low": -1.0,
            "high": 1.0,
            "description": self.description,
            "control_mode": "bfm" if robot == "G1Dex3" else "ik",
            "scale": 1.0,
            "fields": fields,
        }

    def reset(self, seed=0, options=None):
        self.snapshots = {}
        self.pending = None
        result = self.wrapper.reset(seed=int(seed))
        self._check_dim()
        self.instruction = result["task_description"]
        return self._observe(result["observation"])

    def _check_dim(self):
        native_dim = self.wrapper.env.action_space.shape[-1]
        if native_dim != self.dim:
            raise RuntimeError(
                f"{self.robot_type} expected {self.dim} actions, got {native_dim}"
            )

    def reset_batch(self, seeds, options=None):
        self.snapshots = {}
        self.pending = None
        n = self.num_envs
        result = self.wrapper.reset_vector([0] * n, [0] * n, seeds=seeds)
        self._check_dim()
        self.instructions = result["task_descriptions"]
        self.grades = [None] * n
        self.running = []
        return [self._observe(result["observation"], i) for i in range(n)]

    @contextmanager
    def _capture(self, render):
        self.snapshots = {}
        self.pending = None
        if render:
            yield
            return
        # The wrapper normally copies all RGB tensors to the host on step.
        # Retain the GPU views until a terminal refresh or the next command.
        convert = self.wrapper._convert_obs

        def defer(obs):
            self.pending = obs["rgb_camera"]
            return convert({"policy": obs["policy"]})

        with patch.object(self.wrapper, "_convert_obs", defer):
            yield

    def step_batch(self, actions, render=True):
        # active_env_ids masks evidence, not physics. Never resume a retired row.
        self.running = [i for i, a in enumerate(actions) if a is not None]
        commands = np.zeros((self.num_envs, 1, self.dim), dtype=np.float32)
        for i in self.running:
            commands[i, 0] = self._command(actions[i])
        with self._capture(render):
            obs, _, info = self.wrapper.step(commands, active_env_ids=self.running)
        results = [None] * self.num_envs
        for i in self.running:
            success = bool(info.get("success", [False] * self.num_envs)[i])
            timeout = bool(info["timeout"][i])
            results[i] = (
                self._observe(obs, i),
                float(success),
                bool(info["env_done"][i]) and not timeout,
                timeout,
                {"success": success},
            )
        return results

    def verify_batch(self):
        # An inactive row has no current observation and cannot be queried.
        if self.running:
            flags = self.wrapper.evaluate(env_ids=self.running)["success"]
            for i, flag in zip(self.running, flags, strict=True):
                self.grades[i] = {
                    "success": bool(flag),
                    "reward": float(flag),
                    "steps": self.wrapper.step_counts[i],
                }
        return self.grades

    def _observe(self, obs, lane=None):
        from robowild.utils.isaaclab_compat import as_torch

        i = 0 if lane is None else lane
        instruction = self.instruction if lane is None else self.instructions[i]
        env = self.wrapper.env.unwrapped
        if lane is None or i == 0 or not hasattr(self, "origins"):
            self.origins = as_torch(env.scene.env_origins).cpu().numpy()
        if "rgb_camera" in obs:
            self.snapshots[i] = _snapshot(
                obs["rgb_camera"], env.scene.sensors, i, self.origins[i]
            )
        state = {
            key: value[i].reshape(-1).tolist()
            for key, value in obs["policy"].items()
            if key != "actions"
        }
        proprio = [x for values in state.values() for x in values]
        return dict(
            **self.snapshots.get(i, {}),
            robot_state=_robot_state(env, self.robot_type, i, self.origins[i]),
            proprio=proprio,
            instruction=instruction,
            state=dict(robot_type=self.robot_type, action=self.description, **state),
        )

    def render(self):
        return self.render_snapshot()["images"]

    def render_snapshot(self, lane=0):
        if lane not in self.snapshots:
            sensors = self.wrapper.env.unwrapped.scene.sensors
            self.snapshots[lane] = _snapshot(
                self.pending, sensors, lane, self.origins[lane]
            )
        return self.snapshots[lane].copy()

    def render_batch(self):
        return [
            self.render_snapshot(i)["images"] if i in self.running else {}
            for i in range(self.num_envs)
        ]

    def _command(self, action):
        command = np.asarray(action, dtype=np.float32)
        if command.shape != (self.dim,) or not np.isfinite(command).all():
            raise ValueError(f"Expected {self.dim} finite {self.robot_type} targets")
        return _native_action(self.robot_type, command)

    def step(self, action, render=True):
        with self._capture(render):
            obs, done, info = self.wrapper.step(self._command(action))
        success = bool(info.get("success", False))
        timeout = bool(info.get("timeout", False))
        return (
            self._observe(obs),
            float(success),
            done and not timeout,
            timeout,
            {"success": success},
        )

    def grade(self):
        # The wrapper retains terminal results even when Isaac Lab auto-resets.
        success = bool(self.wrapper.evaluate()["success"][0])
        return {
            "success": success,
            "reward": float(success),
            "steps": self.wrapper.step_count,
        }

    def close(self):
        self.wrapper.close()


def make_world(task_id: str, robot_type: str, max_steps: int, num_envs: int = 1):
    return RoboWildWorld(task_id, robot_type, max_steps, num_envs)
