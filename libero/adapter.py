"""Chamber native world backed by the official LIBERO simulator."""

import json
import os
import tempfile
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Literal

import numpy as np

CAMERAS = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}


@contextmanager
def _preserve_rng():
    """Keep simulator construction and fixture sampling local to the call."""
    state = np.random.get_state()
    try:
        yield
    finally:
        np.random.set_state(state)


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


def _init_range(bounds, parent: tuple[int, int]) -> tuple[int, int]:
    if bounds is None:
        return parent
    if (
        not isinstance(bounds, (list, tuple))
        or len(bounds) != 2
        or any(type(i) is not int for i in bounds)
        or not parent[0] <= bounds[0] <= bounds[1] <= parent[1]
    ):
        raise ValueError(
            f"allowed_init_range must be inclusive [lo, hi] within {parent}"
        )
    return tuple(bounds)


class LiberoWorld:
    camera_depths = True
    principal_point = "edge"
    stop_on_success = True

    @_preserve_rng()
    def __init__(
        self,
        suite: str,
        task_id: int,
        camera_height: int = 256,
        camera_width: int = 256,
        *,
        allowed_init_range: list[int] | tuple[int, int] | None = None,
        camera_depths: bool = True,
        principal_point: Literal["edge", "pixel_center"] = "edge",
        stop_on_success: bool = True,
        terminal_hold_steps: int = 0,
    ):
        if type(camera_depths) is not bool or type(stop_on_success) is not bool:
            raise ValueError("camera_depths and stop_on_success must be booleans")
        if principal_point not in ("edge", "pixel_center"):
            raise ValueError("principal_point must be edge or pixel_center")
        if type(terminal_hold_steps) is not int or terminal_hold_steps < 0:
            raise ValueError("terminal_hold_steps must be a non-negative integer")
        self.camera_depths = camera_depths
        self.principal_point = principal_point
        self.stop_on_success = stop_on_success
        self.terminal_hold_steps = terminal_hold_steps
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
        self.allowed_init_range = _init_range(
            allowed_init_range, (0, len(self.states) - 1)
        )
        self.resolution = [camera_width, camera_height]
        self.env = OffScreenRenderEnv(
            bddl_file_name=benchmark.get_task_bddl_file_path(task_id),
            camera_heights=camera_height,
            camera_widths=camera_width,
            camera_depths=camera_depths,
        )
        self._steps = 0

    @_preserve_rng()
    def reset(self, seed=0, options=None):
        self.tool_closure = None
        options = options or {}
        lo, hi = _init_range(options.get("allowed_init_range"), self.allowed_init_range)
        index = options.get("init_state_idx", seed % len(self.states))
        if type(index) is not int or not lo <= index <= hi:
            raise ValueError(f"init_state_idx must be an integer in [{lo}, {hi}]")
        # LIBERO samples fixture poses from the global NumPy RNG and stores them in the
        # model, which set_init_state() does not restore. BDDLBaseDomain also appends
        # property samplers on every reset without clearing the list, shifting the RNG
        # stream on warm resets for tasks with drawers, cabinets, or stoves.
        sim_env = getattr(self.env, "env", self.env)
        if hasattr(sim_env, "object_property_initializers"):
            sim_env.object_property_initializers.clear()
        np.random.seed(0)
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
        self._verdict = None
        self._ended = False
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
        if self.camera_depths:
            extent = sim.model.stat.extent
            near = sim.model.vis.map.znear * extent
            far = sim.model.vis.map.zfar * extent
        # robosuite.camera_utils.get_camera_intrinsic_matrix uses (w/2, h/2).
        offset = 0.5 if self.principal_point == "pixel_center" else 0.0
        depths, metadata = {}, {}
        for name, camera in CAMERAS.items():
            h, w = images[name].shape[:2]
            i = sim.model.camera_name2id(camera)
            f = 0.5 * h / np.tan(np.deg2rad(sim.model.cam_fovy[i]) / 2)
            pose = np.eye(4)
            pose[:3, :3] = sim.data.cam_xmat[i].reshape(3, 3) @ np.diag([1, -1, -1])
            pose[:3, 3] = sim.data.cam_xpos[i]
            if self.camera_depths:
                z = self.raw[camera + "_depth"][::-1, :, 0].astype(np.float64)
                depths[name] = (near / (1 - z * (1 - near / far))).astype(np.float32)
            metadata[name] = {
                "width": w,
                "height": h,
                "intrinsics": [
                    [f, 0, w / 2 - offset],
                    [0, f, h / 2 - offset],
                    [0, 0, 1],
                ],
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
        self._verdict = None
        success = bool(self.env.check_success())
        # LIBERO's BDDL domain replaces done with check_success(). Preserve
        # explicit terminal signals and leave the action budget to Chamber.
        truncated = bool(info.get("TimeLimit.truncated") or info.get("truncated"))
        terminated = bool(
            info.get("terminated") or (done and not success and not truncated)
        )
        self._ended = terminated or truncated
        return (
            self._observe(render),
            float(reward),
            terminated or (self.stop_on_success and success),
            truncated,
            dict(info, success=success),
        )

    def tool_capabilities(self):
        return ["move_eef", "wait_steps"]

    def execute_command(self, name, args, limit):
        from chamber.rollout.harnesses.tool_motion import osc_steps

        return osc_steps(self, name, args, limit)

    def hold_action(self) -> list[float]:
        """Hold pose and gripper target. Override for other controllers.

        Robosuite 1.4.0 PandaGripper integrates the command sign, so zero
        leaves the target unchanged.
        """
        return [0.0] * 7

    def grade(self):
        if self._verdict is None:
            if self.terminal_hold_steps > 0 and not self._ended:
                held = True
                for tick in range(self.terminal_hold_steps):
                    if self._ended:
                        held = False
                        break
                    _, _, _, _, step_info = self.step(
                        self.hold_action(), render=tick + 1 == self.terminal_hold_steps
                    )
                    if not step_info["success"]:
                        held = False
                success = held
            else:
                success = bool(self.env.check_success())
            self._verdict = {
                "success": success,
                "reward": float(success),
                "steps": self._steps,
            }
        return self._verdict.copy()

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
                        "tcp_description": (
                            "Position is the Panda grip_site, already 97 mm along "
                            "hand +Z from the wrist. Orientation uses the hand body "
                            "axes: +Z points toward the fingertips, the fingers open "
                            "along +Y and -Y and close toward each other, and +X "
                            "is Y cross Z. Use this hand frame for move_eef."
                        ),
                    }
                }
            },
            "description": "End-effector pose delta followed by gripper",
            "observation_spec": {
                "cameras": list(CAMERAS),
                "control_hz": 20,
                "has_depth": self.camera_depths,
                "resolution": {
                    k: getattr(self, "resolution", [256, 256]) for k in CAMERAS
                },
                "proprio_fields": ["eef_pos", "eef_quat", "gripper_qpos"],
            },
        }

    def close(self):
        self.env.close()


def make_world(
    suite: str,
    task_id: int,
    camera_height: int = 256,
    camera_width: int = 256,
    **kwargs,
) -> LiberoWorld:
    return LiberoWorld(suite, task_id, camera_height, camera_width, **kwargs)
