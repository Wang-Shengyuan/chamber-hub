"""Seed-indexed episodes from the pinned LIBERO-Plus classification."""

import hashlib
import io
import json
import os
import random
import tempfile
from contextlib import contextmanager, redirect_stdout
from functools import cache
from pathlib import Path

import numpy as np

CAMERAS = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}
AXES = {
    "layout": "Objects Layout",
    "camera": "Camera Viewpoints",
    "robot": "Robot Initial States",
    "language": "Language Instructions",
    "light": "Light Conditions",
    "background": "Background Textures",
    "noise": "Sensor Noise",
}
CLASSIFICATION_SHA256 = (
    "faa87cce3e3ba434da01df7c77523a391b5f2912e4774330b0aa1be5f6a999e6"
)


@cache
def _config():
    """Keep Plus isolated from any vanilla ~/.libero config in this worker."""
    import libero

    root = Path(next(iter(libero.__path__))) / "libero"
    path = root / "benchmark/task_classification.json"
    if (
        not path.is_file()
        or hashlib.sha256(path.read_bytes()).hexdigest() != CLASSIFICATION_SHA256
    ):
        raise RuntimeError(
            "Expected the pinned LIBERO-Plus checkout and classification"
        )
    config = tempfile.TemporaryDirectory(prefix="libero-plus-")
    paths = {
        "benchmark_root": root,
        "assets": root / "assets",
        "bddl_files": root / "bddl_files",
        "init_states": root / "init_files",
        "datasets": config.name,
    }
    (Path(config.name) / "config.yaml").write_text(json.dumps(paths, default=str))
    os.environ["LIBERO_CONFIG_PATH"] = config.name
    return config, json.loads(path.read_text())


def group_variants(rows, benchmark):
    """Match one-based classification IDs to the suite's zero-based order 0."""
    groups = {axis: [] for axis in AXES}
    axes = {label: axis for axis, label in AXES.items()}
    names = set()
    if len(rows) != benchmark.n_tasks:
        raise ValueError("Incomplete LIBERO-Plus classification")
    for i, row in enumerate(sorted(rows, key=lambda item: item["id"])):
        name = row["name"]
        if row["id"] != i + 1 or name in names or benchmark.get_task(i).name != name:
            raise ValueError(f"LIBERO-Plus task mismatch at index {i}")
        names.add(name)
        groups[axes[row["category"]]].append(row)
    return groups


@cache
def suite_tasks(suite):
    _, classification = _config()
    from libero.libero.benchmark import get_benchmark_dict

    # The constructor prints thousands of IDs to stdout.
    with redirect_stdout(io.StringIO()):
        benchmark = get_benchmark_dict()[suite](task_order_index=0)
    return benchmark, group_variants(classification[suite], benchmark)


@contextmanager
def _skip_cameras(env):
    disabled = []
    try:
        for camera in CAMERAS.values():
            for suffix in ("_image", "_depth"):
                observable = env._observables[camera + suffix]
                if observable.is_enabled():
                    disabled.append(observable)
                    observable._enabled = False
        yield
    finally:
        for observable in disabled:
            observable._enabled = True


def _noisy_frame(image, noise, task_id, step):
    """Apply the official agent-view filter once per captured frame, even on lazy reads."""
    from libero.libero.envs import env_wrapper as filters
    from PIL import Image

    effects = (
        filters.motion_blur,
        filters.gaussian_blur,
        filters.zoom_blur,
        filters.fog,
        filters.glass_blur,
    )
    effect, level = divmod(noise - 1, 10)
    state = np.random.get_state()
    try:
        # Skipping a render must not change the noise on any later frame.
        np.random.seed([task_id, step])
        return effects[effect](Image.fromarray(image), severity=level + 1).astype(
            np.uint8
        )
    finally:
        np.random.set_state(state)


class LiberoPlusWorld:
    def __init__(self, suite, axis, camera_height=256, camera_width=256):
        os.environ.setdefault("MUJOCO_GL", "egl")
        self.suite = suite
        self.axis = axis
        self.benchmark, groups = suite_tasks(suite)
        self.variants = groups[axis]
        self.resolution = [camera_width, camera_height]
        self.env = None

    def reset(self, seed=0, options=None):
        from libero.libero.envs import OffScreenRenderEnv

        row = self.variants[seed % len(self.variants)]
        self.task_id = row["id"] - 1
        self.close()
        random.seed(self.task_id)
        np.random.seed(self.task_id)
        # Pass the complete virtual name. The wrapper parses view, robot and
        # noise parameters before opening the underlying physical BDDL.
        self.env = OffScreenRenderEnv(
            bddl_file_name=self.benchmark.get_task_bddl_file_path(self.task_id),
            camera_heights=self.resolution[1],
            camera_widths=self.resolution[0],
            camera_depths=True,
        )
        self.sim_env = self.env.env
        self.env.reset()
        self.env.set_init_state(self.benchmark.get_task_init_states(self.task_id)[0])
        settle = [0, 0, 0, 0, 0, 0, -1]
        with _skip_cameras(self.sim_env):
            for _ in range(10):
                self.sim_env.step(settle)
        self.sim_env.sim.forward()
        self._steps = 0
        self._capture()
        return dict(
            self._observe(),
            instruction=self.env.language_instruction,
            info=dict(
                row,
                suite=self.suite,
                axis=self.axis,
                seed=seed,
                task_id=self.task_id,
                init_state_idx=0,
            ),
        )

    def _capture(self):
        # Robosuite's periodic sensors can sample early in a control step.
        # Capture both cameras and proprioception at the final physics tick.
        self.raw = self.sim_env._get_observations(force_update=True)
        if self.env.noise:
            self.raw["agentview_image"] = _noisy_frame(
                self.raw["agentview_image"], self.env.noise, self.task_id, self._steps
            )
        self._dirty = False

    def render(self):
        if self._dirty:
            self._capture()
        # Robosuite 1.4's default OpenGL convention starts at the bottom row.
        return {
            name: self.raw[cam + "_image"][::-1].copy() for name, cam in CAMERAS.items()
        }

    def render_snapshot(self):
        return self._observe()

    def _camera_snapshot(self):
        images = self.render()
        sim = self.sim_env.sim
        extent = sim.model.stat.extent
        near = sim.model.vis.map.znear * extent
        far = sim.model.vis.map.zfar * extent
        depths, metadata = {}, {}
        for name, camera in CAMERAS.items():
            h, w = images[name].shape[:2]
            i = sim.model.camera_name2id(camera)
            f = 0.5 * h / np.tan(np.deg2rad(sim.model.cam_fovy[i]) / 2)
            pose = np.eye(4)
            pose[:3, :3] = sim.data.cam_xmat[i].reshape(3, 3) @ np.diag([1, -1, -1])
            pose[:3, 3] = sim.data.cam_xpos[i]
            z = self.raw[camera + "_depth"][::-1, :, 0].astype(np.float64)
            depths[name] = (near / (1 - z * (1 - near / far))).astype(np.float32)
            metadata[name] = {
                "width": w,
                "height": h,
                "intrinsics": [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]],
                "extrinsics": pose.tolist(),
                "convention": "cam_to_world",
                "axes": "opencv",
            }
        return {"images": images, "depths": depths, "cameras_meta": metadata}

    def _observe(self, render=True):
        # Rendering can replace self.raw. Read all robot fields after that refresh.
        snapshot = self._camera_snapshot() if render else {}
        keys = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")
        quat = self.raw["robot0_eef_quat"]  # Robosuite returns xyzw.
        robot = self.sim_env.robots[0]
        arm = {
            "joint_positions": self.sim_env.sim.data.qpos[
                robot._ref_joint_pos_indexes
            ].tolist(),
            "gripper_position": self.raw["robot0_gripper_qpos"].tolist(),
            "ee_pose": np.r_[self.raw["robot0_eef_pos"], quat[3], quat[:3]].tolist(),
        }
        return dict(
            **snapshot,
            robot_state={"frame": "world", "arms": {"arm": arm}},
            proprio=np.concatenate([self.raw[k] for k in keys]).tolist(),
        )

    def step(self, action, render=True):
        action = np.asarray(action, dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Expected seven finite action values")
        action = action.clip(-1, 1)
        # Plus's wrapper unconditionally reads agentview_image for noise.
        # Step its underlying simulator and defer only that image filter.
        with _skip_cameras(self.sim_env):
            _, _, done, _ = self.sim_env.step(action)
            self.sim_env.sim.forward()
            if not render:
                self.raw = self.sim_env._get_observations(force_update=True)
        self._dirty = not render
        self._steps += 1
        if render:
            self._capture()
        success = bool(self.env.check_success())
        return (
            self._observe(render),
            float(success),
            bool(done or success),
            False,
            {"success": success},
        )

    def grade(self):
        success = bool(self.env.check_success())
        return {"success": success, "reward": float(success), "steps": self._steps}

    def action_space_info(self):
        fields = [
            {
                "name": name,
                "size": size,
                "mode": mode,
                "unit": "normalized",
                "low": -1.0,
                "high": 1.0,
                "description": desc,
            }
            for name, size, mode, desc in [
                ("translation", 3, "delta", "End-effector dx, dy, dz"),
                ("rotation", 3, "delta", "End-effector rotation about x, y, z"),
                ("gripper", 1, "closure", "-1 open, +1 close"),
            ]
        ]
        return {
            "dim": 7,
            "low": -1.0,
            "high": 1.0,
            "fields": fields,
            "control_mode": "pose_delta",
            "frame": "world",
            "rotation_rep": "axis_angle",
            "scale": [0.05] * 3 + [0.5] * 3 + [1.0],
            "robot_spec": {
                "arms": {
                    "arm": {
                        "dof": 7,
                        "gripper": {"open": -1, "close": 1},
                        "tcp_frame": "ee",
                        "tcp_offset": [0, 0, 0],
                    }
                }
            },
            "description": "End-effector pose delta followed by gripper",
            "observation_spec": {
                "cameras": list(CAMERAS),
                "control_hz": 20,
                "has_depth": True,
                "resolution": {k: self.resolution for k in CAMERAS},
                "proprio_fields": ["eef_pos", "eef_quat", "gripper_qpos"],
            },
        }

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


def make_world(
    suite: str, axis: str, camera_height: int = 256, camera_width: int = 256
):
    return LiberoPlusWorld(suite, axis, camera_height, camera_width)
