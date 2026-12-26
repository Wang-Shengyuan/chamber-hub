"""Chamber native world backed by the official LIBERO simulator."""

import json
import os
import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np

CAMERAS = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}


def benchmarks():
    """Initialize LIBERO without prompting or changing a user's configuration."""
    import libero

    config = Path(os.getenv("LIBERO_CONFIG_PATH", Path.home() / ".libero"))
    if not (config / "config.yaml").is_file():
        root = Path(next(iter(libero.__path__))) / "libero"
        config = Path(tempfile.mkdtemp(prefix="libero-"))
        paths = {
            "benchmark_root": root,
            "assets": root / "assets",
            "bddl_files": root / "bddl_files",
            "init_states": root / "init_files",
            "datasets": config,
        }
        (config / "config.yaml").write_text(json.dumps(paths, default=str))
        os.environ["LIBERO_CONFIG_PATH"] = str(config)
    from libero.libero.benchmark import get_benchmark_dict

    return get_benchmark_dict()


@contextmanager
def _skip_cameras(env):
    observables = getattr(env, "_observables", {})
    disabled = []
    try:
        for camera in CAMERAS.values():
            for suffix in ("_image", "_depth"):
                observable = observables.get(camera + suffix)
                if observable is not None and observable._enabled:
                    disabled.append(observable)
                    observable._enabled = False
        yield
    finally:
        for observable in disabled:
            observable._enabled = True


class LiberoWorld:
    def __init__(self, suite, task_id, camera_height, camera_width):
        os.environ.setdefault("MUJOCO_GL", "egl")
        benchmark = benchmarks()[suite]()
        from libero.libero.envs import OffScreenRenderEnv

        task = benchmark.get_task(task_id)
        self.meta = {
            "suite": suite,
            "task_id": task_id,
            "task_name": task.name,
            "language": task.language,
        }
        self.states = benchmark.get_task_init_states(task_id)
        self.resolution = [camera_width, camera_height]
        self.env = OffScreenRenderEnv(
            bddl_file_name=benchmark.get_task_bddl_file_path(task_id),
            camera_heights=camera_height,
            camera_widths=camera_width,
            camera_depths=True,
        )
        self._steps = 0

    def reset(self, seed=0, options=None):
        index = seed % len(self.states)
        self.env.reset()
        self.env.set_init_state(self.states[index])
        self.sim_env = getattr(self.env, "env", self.env)
        settle = [0, 0, 0, 0, 0, 0, -1]
        with _skip_cameras(self.sim_env):
            for _ in range(9):
                self.env.step(settle)
        self.raw, *_ = self.env.step(settle)
        self._dirty = False
        self._steps = 0
        return dict(
            self._observe(), info=dict(self.meta, seed=seed, init_state_idx=index)
        )

    def render(self):
        if self._dirty:
            self.raw = self.sim_env._get_observations(force_update=True)
            self._dirty = False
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
        with nullcontext() if render else _skip_cameras(self.sim_env):
            self.raw, reward, done, info = self.env.step(action.clip(-1, 1))
        self._dirty = not render and hasattr(self.sim_env, "_get_observations")
        self._steps += 1
        success = bool(self.env.check_success())
        return (
            self._observe(render),
            float(reward),
            bool(done or success),
            False,
            dict(info, success=success),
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
                "resolution": {
                    k: getattr(self, "resolution", [256, 256]) for k in CAMERAS
                },
                "proprio_fields": ["eef_pos", "eef_quat", "gripper_qpos"],
            },
        }

    def close(self):
        self.env.close()


def make_world(
    suite: str, task_id: int, camera_height: int = 256, camera_width: int = 256
):
    return LiberoWorld(suite, task_id, camera_height, camera_width)
