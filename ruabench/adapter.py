"""Single-environment Chamber adapter for RUABench's native manual SDK."""

import multiprocessing
import os
import shutil
import sys
import tempfile
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

PRESETS = {
    "offline": "offline",
    "online_slow": "low",
    "online_medium": "medium",
    "online_realtime": "realtime",
}

# RUABench publishes limits in action_spec only for dexterous robots.
# Parallel-gripper limits from the release USD revolute joints, in radians.
PANDA = [
    (-2.8973, 2.8973),
    (-1.7628, 1.7628),
    (-2.8973, 2.8973),
    (-3.0718, -0.0698),
    (-2.8973, 2.8973),
    (-0.0175, 3.7525),
    (-2.8973, 2.8973),
]
ARX5 = [
    (-np.pi, np.pi),
    (0, 3.665),
    (0, np.pi),
    (-np.pi / 2, np.pi / 2),
    (-np.pi / 2, np.pi / 2),
    (-2.094, 2.094),
]


def _runtime():
    env = os.environ
    env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    env.setdefault("ACCEPT_EULA", "Y")
    env.setdefault("PXR_WORK_THREAD_LIMIT", "8")
    if checkout := env.get("RUABENCH_ROOT"):
        root = Path(checkout).resolve()
        overlay = Path(env.get("RUABENCH_OVERLAY", root.parent / "overlay"))
        paths = [str(root)]
        if overlay.is_dir():
            paths.insert(0, str(overlay))
            # The offline extension overlay locates exts/ relative to D.
            env.setdefault("D", str(overlay.parent))
        sys.path[:] = paths + [p for p in sys.path if p not in paths]
        if env.get("PYTHONPATH"):
            paths.extend(env["PYTHONPATH"].split(os.pathsep))
        env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
    if not (scratch := env.get("CHAMBER_WORKER_SCRATCH")):
        return
    for key, name in (
        ("KIT_CACHE", "kit"),
        ("COMPILER_TMP_ROOT", "compiler"),
        ("BUFFER_DIR", "buffers"),
        ("TEXTURE_CACHE", "textures"),
    ):
        var = "RUABENCH_" + key
        if var in env:
            continue
        target = Path(scratch) / name
        if key == "KIT_CACHE" and (seed := env.get("RUABENCH_SEED_CACHE_ROOT")):
            scene = (
                env.get("CHAMBER_WORKER_ID", "")
                .rsplit("-w", 1)[0]
                .removeprefix("ruabench-")
            )
            source = Path(seed) / f"kit-{scene}"
            if not source.is_dir():
                source = Path(seed)
            if (source / "physics").is_dir() or (source / "renderer").is_dir():
                shutil.copytree(source, target)
        target.mkdir(exist_ok=True)
        env[var] = str(target)


def _sensor_worker(*args, render, **kwargs):
    """Read the actual camera poses in the SDK process that owns the renderer."""
    from ruabench.core.types import Pose
    from ruabench.env.camera import CameraUtils
    from ruabench.runner import environment

    cls = environment.RUABenchEnvironment
    observe = cls.observe

    def calibrated(env, **options):
        if render.value:
            obs = observe(env, **options)
        else:
            # Keep SDK physics and recording intact. Skip the image buffers
            # only while assembling an intermediate proprioceptive reply.
            with patch.object(env, "renderer", None):
                obs = observe(env, **options)
        slot = env.slots[0]
        robots = slot.world.robots
        for name, robot in robots.items():
            state = obs["proprio"]
            if len(robots) > 1:
                state = state[name]
            tcp = state["tcp_pose"][0]
            base = Pose(**robot.description()["base_pose"])
            ee = base.compose(Pose(tcp[:3], tcp[3:]))
            state["ee_world"] = [*ee.position_m, *ee.orientation_wxyz]
        if not render.value:
            return obs
        camera = env.config.environment.camera
        receipt = env.renderer.last["cameras"]
        obs["calibration"] = {}
        for name in obs["images"]:
            optics = (
                slot.world.camera.camera_pose(camera.view)
                if name == "external"
                else CameraUtils.wrist_mount(camera, name)
            )
            obs["calibration"][name] = (
                receipt[name]["poses"][0],
                optics["vertical_fov_degrees"],
            )
        return obs

    with patch.object(cls, "observe", calibrated):
        return environment._environment_worker(*args, **kwargs)


def _snapshot(obs):
    from scipy.spatial.transform import Rotation

    images, depths, metadata = {}, {}, {}
    for name, frame in obs["images"].items():
        images[name] = frame["rgb"][0, ..., :3].copy()
        h, w = images[name].shape[:2]
        z = np.asarray(frame["depth"][0], dtype=np.float32).reshape(h, w)
        depths[name] = np.where(np.isfinite(z) & (z > 0), z, np.float32(0))
        pose, fov = obs["calibration"][name]
        f = h / (2 * np.tan(np.deg2rad(fov) / 2))
        transform = np.eye(4)
        transform[:3, 3] = pose[:3]
        rotation = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
        transform[:3, :3] = rotation @ np.diag([1, -1, -1])
        metadata[name] = {
            "width": w,
            "height": h,
            "intrinsics": [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]],
            "extrinsics": transform.tolist(),
            "convention": "cam_to_world",
            "axes": "opencv",
        }
    return {"images": images, "depths": depths, "cameras_meta": metadata}


class RUABenchWorld:
    def __init__(self, task_id, mode):
        if mode not in PRESETS:
            raise ValueError(f"Unknown mode {mode!r}, expected one of {tuple(PRESETS)}")
        _runtime()
        from ruabench.runner import RUABenchEnvironment, environment, resolve_episode

        self.output = tempfile.TemporaryDirectory(prefix="ruabench-")
        config = resolve_episode(
            task_id, difficulty=PRESETS[mode], output=self.output.name, depth=True
        )
        arms = config.environment.robot.arms
        self.arms = arms
        if set(arms) == {"right", "left"}:
            self.arms = {side: arms[side] for side in ("right", "left")}
        self.mode = mode
        self.replayable = mode == "offline"
        self.dim = sum(
            len(arm.arm_joint_names)
            + (1 if arm.gripper_max_width_m is not None else len(arm.hand_joint_names))
            for arm in self.arms.values()
        )
        # The SDK owns its simulation and rendering processes. Spawn before the
        # Chamber handshake so Kit output inherits the worker's redirected stdout.
        # Chamber loads files under synthetic names. Spawn needs the importable
        # name from the adapter directory that Chamber adds to sys.path.
        from adapter import _sensor_worker

        # The RPC serializes access. A lock would leave a named semaphore
        # behind when Chamber fast-exits the simulator worker.
        self.capture = multiprocessing.get_context("spawn").RawValue("b", True)
        worker = partial(_sensor_worker, render=self.capture)
        with patch.object(environment, "_environment_worker", worker):
            self.env = RUABenchEnvironment(config, action_mode="joint_abs")
        self._limits()

    def action_space_info(self):
        fields, start = [], 0
        arms = {}
        for side, arm in self.arms.items():
            dex = arm.gripper_max_width_m is None
            public = side if len(self.arms) > 1 else "arm"
            arms[public] = {
                "dof": len(arm.arm_joint_names),
                "gripper": {"hand_type": "Wave01", "dof": len(arm.hand_joint_names)}
                if dex
                else {"open": arm.gripper_max_width_m, "close": 0},
                "tcp_frame": "ee",
                "tcp_offset": [0, 0, 0],
            }
            parts = [
                ("arm", len(arm.arm_joint_names), "rad", "Arm joint targets"),
                ("gripper", len(arm.hand_joint_names), "rad", "Finger joint targets")
                if dex
                else ("gripper", 1, "m", "Gripper width"),
            ]
            for name, size, unit, desc in parts:
                end = start + size
                low, high = self.low[start:end].tolist(), self.high[start:end].tolist()
                if dex and name == "gripper":
                    # Wave01 opens at zero. Curl flexion joints while holding spread.
                    opened = getattr(arm, "open_hand_positions", [0.0] * size)
                    curl = [
                        0.0 if str(joint).endswith("_AA") else 1.0
                        for joint in arm.hand_joint_names
                    ]
                    arms[public]["gripper"].update(
                        open=np.clip(opened, low, high).tolist(),
                        close=np.clip(curl, low, high).tolist(),
                    )
                fields.append(
                    {
                        "name": f"{public}_{name}" if len(self.arms) > 1 else name,
                        "size": size,
                        "unit": unit,
                        "mode": "absolute",
                        "low": low,
                        "high": high,
                        "description": desc,
                    }
                )
                start = end
        return {
            "dim": self.dim,
            "low": self.low.tolist(),
            "high": self.high.tolist(),
            "fields": fields,
            "control_mode": "joint_abs",
            "scale": 1.0,
            "frame": "joint",
            "rotation_rep": "joint_angles",
            "description": "Arm then end effector, in order: "
            + " then ".join(self.arms),
            "robot_spec": {"arms": arms},
            "observation_spec": {"has_depth": True, "proprio_fields": fields},
        }

    def _limits(self, spec=None):
        bounds = []
        for name, arm in self.arms.items():
            if arm.gripper_max_width_m is None:
                if spec is None:  # SDK publishes dexterous limits on reset.
                    bounds.extend(
                        [(-4.0, 4.0)]
                        * (len(arm.arm_joint_names) + len(arm.hand_joint_names))
                    )
                    continue
                entry = spec["arms"][name] if len(self.arms) > 1 else spec
                bounds.extend(entry["arm_joint_limits"])
                bounds.extend(entry["hand_joint_limits"])
            else:
                # PhysX converts USD degrees to float32 radians. Its validator
                # rejects even a one-ulp excursion beyond the converted limit.
                joints = PANDA if arm.name == "panda" else ARX5
                bounds.extend((lo + 1e-5, hi - 1e-5) for lo, hi in joints)
                bounds.append((0, arm.gripper_max_width_m))
        self.low, self.high = np.asarray(bounds).T

    def reset(self, seed=0, options=None):
        obs, self.info = self.env.reset(seeds=[int(seed)])
        self._limits(self.env.action_spec)
        self.steps = 0
        actual = int(self.info["seed"][0])
        return dict(
            self._observe(obs),
            info={"seed": actual, "actual_seed": actual, "mode": self.mode},
        )

    def _observe(self, obs):
        self.snapshot = _snapshot(obs) if obs["images"] else None
        arms = {}
        positions = []
        for name, arm in self.arms.items():
            state = obs["proprio"]
            if len(self.arms) > 1:
                state = state[name]
            hand = (
                "hand_joint_position"
                if arm.gripper_max_width_m is None
                else "gripper_width"
            )
            positions.extend((state["joint_position"][0], state[hand][0]))
            arms[name if len(self.arms) > 1 else "arm"] = {
                "joint_positions": state["joint_position"][0].tolist(),
                "gripper_position": state[hand][0].tolist(),
                "ee_pose": state["ee_world"],
            }
        instruction = obs["instruction"][0]
        return dict(
            **(self.snapshot or {}),
            robot_state={"frame": "world", "arms": arms},
            proprio=np.concatenate(positions).tolist(),
            instruction=instruction,
            state={"instruction": instruction},
        )

    def render(self):
        return self.render_snapshot()["images"]

    def render_snapshot(self):
        if self.snapshot is None:
            self._observe(self.env.observe())
        return self.snapshot.copy()

    def step(self, action, render=True):
        targets = np.asarray(action, dtype=float)
        if targets.shape != (self.dim,) or not np.isfinite(targets).all():
            raise ValueError(
                f"Expected {self.dim} finite joint and end-effector targets"
            )
        targets = np.clip(targets, self.low, self.high)
        commands = {}
        offset = 0
        for name, arm in self.arms.items():
            split = offset + len(arm.arm_joint_names)
            dex = arm.gripper_max_width_m is None
            end = split + (len(arm.hand_joint_names) if dex else 1)
            field = "hand_positions_rad" if dex else "gripper_width_m"
            commands[name] = {
                "values": targets[None, offset:split],
                field: targets[None, split:end],
            }
            offset = end
        payload = (
            {"arms": commands} if len(commands) > 1 else next(iter(commands.values()))
        )
        self.capture.value = render
        try:
            obs, reward, done, timeout, self.info = self.env.step(payload)
        finally:
            self.capture.value = True
        self.steps += 1
        return (
            self._observe(obs),
            float(reward[0]),
            bool(done[0]),
            bool(timeout[0]),
            self.grade(),
        )

    def grade(self):
        success = bool(self.info["success"][0])
        score = float(self.info["score"][0])
        reward = 1.0 if success else float(np.clip(score / 100, 0, 1))
        return {
            "success": success,
            "reward": reward,
            "raw_score": score,
            "score": score,
            "steps": self.steps,
        }

    def close(self):
        try:
            self.env.close()
        finally:
            self.output.cleanup()


def make_world(task_id: str, mode: str = "offline"):
    return RUABenchWorld(task_id, mode)
