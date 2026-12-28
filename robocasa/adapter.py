"""Chamber native world for the RoboCasa 1.0.1 kitchen registry."""

import os
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np

CAMERAS = {
    "left": "robot0_agentview_left",
    "right": "robot0_agentview_right",
    "wrist": "robot0_eye_in_hand",
}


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


class KitchenWorld:
    def __init__(self, env_name, robots, height, width, split="pretrain"):
        os.environ.setdefault("MUJOCO_GL", "egl")
        import robocasa.models
        from robosuite import macros

        if robocasa.__version__ != "1.0.1":
            raise RuntimeError(f"Expected RoboCasa 1.0.1, found {robocasa.__version__}")

        # RoboCasa resolves several asset paths at import time. Use one shared
        # package symlink instead of changing module globals between episodes.
        root = os.getenv("ROBOCASA_ASSET_ROOT")
        if root and Path(root).resolve() != Path(robocasa.models.assets_root).resolve():
            raise ValueError(
                "Link robocasa/models/assets to ROBOCASA_ASSET_ROOT before starting"
            )
        self.flip = macros.IMAGE_CONVENTION == "opengl"
        self.resolution = [width, height]
        self.config = {
            "env_name": env_name,
            "split": split,
            "robots": robots,
            "camera_names": list(CAMERAS.values()),
            "camera_heights": height,
            "camera_widths": width,
        }
        self.env = None

    def reset(self, seed=0, options=None):
        self.tool_closure = None
        from robocasa.utils.env_utils import create_env

        # The constructor seeds the scene sampler and its nested generators.
        self.close()
        trial_index = int(seed)
        self.env = create_env(**self.config, seed=trial_index)
        # create_env hardcodes camera_depths=False. Kitchen builds its
        # observables on reset, with RGB and depth from one sim.render call.
        self.env.camera_depths = [True] * len(CAMERAS)
        self.raw = self.env.reset()
        self.sim_env = self.env
        self._dirty = False
        self.steps = 0
        lang = self.env.get_ep_meta()["lang"]
        info = {
            "seed": trial_index,
            "trial_index": trial_index,
            "split": self.config["split"],
            "lang": lang,
            "layout_id": int(self.env.layout_id),
            "style_id": int(self.env.style_id),
        }
        return dict(self._observe(), instruction=lang, info=info)

    def render(self):
        if self._dirty:
            self.raw = self.sim_env._get_observations(force_update=True)
            self._dirty = False
        images = {}
        for name, camera in CAMERAS.items():
            image = self.raw[camera + "_image"]
            images[name] = (image[::-1] if self.flip else image).copy()
        return images

    def render_snapshot(self):
        return self._observe()

    def _camera_snapshot(self):
        images = self.render()
        sim = self.sim_env.sim
        near = sim.model.vis.map.znear * sim.model.stat.extent
        far = sim.model.vis.map.zfar * sim.model.stat.extent
        depths, metadata = {}, {}
        for name, camera in CAMERAS.items():
            h, w = images[name].shape[:2]
            i = sim.model.camera_name2id(camera)
            f = 0.5 * h / np.tan(np.deg2rad(sim.model.cam_fovy[i]) / 2)
            pose = np.eye(4)
            pose[:3, :3] = sim.data.cam_xmat[i].reshape(3, 3) @ np.diag([1, -1, -1])
            pose[:3, 3] = sim.data.cam_xpos[i]
            z = self.raw[camera + "_depth"][..., 0]
            z = np.asarray(z[::-1] if self.flip else z, dtype=np.float64)
            z = np.nan_to_num(z, nan=1.0).clip(0, 1)
            depths[name] = (near / (1 - z * (1 - near / far))).astype(np.float32)
            metadata[name] = {
                "width": w,
                "height": h,
                # Match robosuite.camera_utils.get_camera_intrinsic_matrix.
                "intrinsics": [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]],
                "extrinsics": pose.tolist(),
                "convention": "cam_to_world",
                "axes": "opencv",
            }
        return {"images": images, "depths": depths, "cameras_meta": metadata}

    def _observe(self, render=True):
        # Rendering can replace self.raw. Read all robot fields after that refresh.
        snapshot = self._camera_snapshot() if render else {}
        keys = (
            "robot0_gripper_qpos",
            "robot0_base_pos",
            "robot0_base_quat",
            "robot0_base_to_eef_pos",
            "robot0_base_to_eef_quat",
        )

        def pose(position, orientation):
            q = self.raw[orientation]  # robosuite returns xyzw
            return np.r_[self.raw[position], q[3], q[:3]].tolist()

        robot = self.sim_env.robots[0]
        # OSC's origin is the arm centre, which can differ from the chassis site.
        base_pose = pose("robot0_base_pos", "robot0_base_quat")
        if hasattr(robot, "composite_controller"):
            from robosuite.utils.transform_utils import mat2quat

            xyz, rotation = robot.composite_controller.get_controller_base_pose("right")
            base_pose = np.r_[xyz, np.roll(mat2quat(rotation), 1)].tolist()
        arm = {
            "joint_positions": self.sim_env.sim.data.qpos[
                robot._ref_arm_joint_pos_indexes
            ].tolist(),
            "gripper_position": self.raw["robot0_gripper_qpos"].tolist(),
            "ee_pose": pose("robot0_eef_pos", "robot0_eef_quat_site"),
        }
        return dict(
            **snapshot,
            robot_state={
                "frame": "world",
                "base_pose": base_pose,
                "arms": {"arm": arm},
            },
            proprio=np.concatenate([self.raw[k] for k in keys]).tolist(),
        )

    def step(self, action, render=True):
        action = np.asarray(action, dtype=float)
        if action.shape != (self.env.action_dim,) or not np.isfinite(action).all():
            raise ValueError(f"Expected {self.env.action_dim} finite action values")
        with nullcontext() if render else _skip_cameras(self.sim_env):
            self.raw, reward, done, info = self.env.step(action)
        self._dirty = not render and hasattr(self.sim_env, "_get_observations")
        self.steps += 1
        success = bool(self.env._check_success())
        return (
            self._observe(render),
            float(reward),
            bool(done or success),
            False,
            dict(info, success=success),
        )

    def tool_capabilities(self):
        return (
            ["move_eef", "wait_steps", "move_base"] if self.env.action_dim == 12 else []
        )

    def execute_command(self, name, args, limit):
        from chamber.rollout.harnesses.tool_motion import osc_steps

        return osc_steps(self, name, args, limit)

    def grade(self):
        success = bool(self.env._check_success())
        return {"success": success, "reward": float(success), "steps": self.steps}

    def action_space_info(self):
        dim = self.env.action_dim if self.env is not None else 12
        low, high = getattr(self.env, "action_spec", (-np.ones(dim), np.ones(dim)))
        low, high = (
            np.broadcast_to(low, dim).tolist(),
            np.broadcast_to(high, dim).tolist(),
        )
        parts = (
            [
                ("translation", 3, "delta", "End-effector dx, dy, dz"),
                ("rotation", 3, "delta", "End-effector rotation about x, y, z"),
                ("gripper", 1, "closure", "-1 open, +1 close"),
                (
                    "base",
                    4,
                    "motion",
                    "Mobile manipulation controls in controller order",
                ),
                ("mode", 1, "selector", "Arm/base mode"),
            ]
            if dim == 12
            else [("controls", dim, "native", "Native controller order")]
        )
        fields, start = [], 0
        for name, size, mode, desc in parts:
            end = start + size
            fields.append(
                {
                    "name": name,
                    "size": size,
                    "unit": "normalized",
                    "mode": mode,
                    "low": low[start:end],
                    "high": high[start:end],
                    "description": desc,
                }
            )
            start = end
        control = {}
        if dim == 12:
            # HybridMobileBase uses the achieved EE pose for nonpositive modes.
            fields[-2]["neutral"] = [0.0] * 4
            fields[-1]["neutral"] = -1.0
            control = {
                "control_mode": "pose_delta",
                "frame": "base",
                "rotation_rep": "axis_angle",
                "scale": [0.05] * 3 + [0.5] * 3 + [1.0] * 6,
            }
        return {
            **control,
            "dim": dim,
            "low": low,
            "high": high,
            "fields": fields,
            "robot_spec": {
                "mobile_base": True,
                "arms": {
                    "arm": {
                        "dof": 7,
                        "gripper": {"open": -1, "close": 1},
                        "tcp_frame": "ee",
                        "tcp_offset": [0, 0, 0],
                    }
                },
            },
            "observation_spec": {
                "cameras": list(CAMERAS),
                "has_depth": True,
                "resolution": {
                    k: getattr(self, "resolution", [256, 256]) for k in CAMERAS
                },
                "proprio_fields": [
                    "gripper_qpos",
                    "base_pos",
                    "base_quat",
                    "base_to_eef_pos",
                    "base_to_eef_quat",
                ],
            },
            "description": "PandaOmron mobile manipulation"
            if dim == 12
            else "Native controls",
        }

    def close(self):
        if self.env is not None:
            self.env.close()
            self.env = None


def make_world(
    env_name: str,
    robots: str = "PandaOmron",
    camera_height: int = 256,
    camera_width: int = 256,
    split: str | None = "pretrain",
):
    return KitchenWorld(env_name, robots, camera_height, camera_width, split)
