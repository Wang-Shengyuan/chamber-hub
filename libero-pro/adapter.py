"""Chamber world for the pinned LIBERO-Pro simulator and evaluation data."""

import json
import os
import random
import tempfile
from contextlib import contextmanager, nullcontext
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

CAMERAS = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}
SUFFIXES = {"language": "lan", "object": "object", "swap": "swap", "task": "task"}
GENERATED_COUNT = 50
CASES = (
    "clean",
    "visual_noise_glare",
    "camera_view_angle",
    "runtime_object_move",
    "object_texture",
    "view_occlusion",
    "object_shape",
    "initial_pose_position_angle",
)


def upstream():
    import perturbation

    return Path(perturbation.__file__).resolve().parent


@cache
def configure(root):
    # Never use an existing vanilla LIBERO config or let upstream prompt on stdin.
    config = tempfile.TemporaryDirectory(prefix="libero-pro-")
    paths = {
        "benchmark_root": root,
        "assets": root / "assets",
        "bddl_files": root / "bddl_files",
        "init_states": root / "init_files",
        "datasets": root,
    }
    (Path(config.name) / "config.yaml").write_text(json.dumps(paths, default=str))
    os.environ["LIBERO_CONFIG_PATH"] = config.name
    return config


def files(root, suite, variant, task):
    if variant in CASES:
        data = Path(os.environ["LIBERO_PRO_DATA"])
        base = (
            root / "bddl_files"
            if variant == "clean"
            else (data / "bddl_files" / f"{CASES.index(variant):02}_{variant}" / "bddl")
        )
        return (
            base / suite / f"{task}.bddl",
            data / "init_files" / suite / f"{task}.pruned_init",
        )
    if variant in SUFFIXES:
        root = Path(os.environ["LIBERO_PRO_DATA"])
        folder = f"{suite}_{SUFFIXES[variant]}"
    elif variant.startswith(("x0.", "y0.")):
        folder = f"{suite}_temp_{variant}"
    else:
        return root / "bddl_files" / suite / f"{task}.bddl", None
    return (
        root / "bddl_files" / folder / f"{task}.bddl",
        root / "init_files" / folder / f"{task}.pruned_init",
    )


def perturb(bddl, suite, variant):
    import perturbation
    import yaml

    root = upstream()
    configs = yaml.safe_load((root / "evaluation_config.yaml").read_text())
    paths = {k: root / v for k, v in configs["ood_task_configs"].items()}
    flags = perturbation.PerturbFlags(**{"use_" + k: True for k in variant.split("+")})
    state = random.getstate()
    try:
        # The swap stage uses Python's global RNG even when seed is supplied.
        random.seed(28)
        with tempfile.TemporaryDirectory() as tmp:
            if flags.use_object:
                # eafdb80 has a missing YAML key at line 39. The source BDDL
                # names this fixture wooden_cabinet, as do adjacent mappings.
                text = paths["object"].read_text()
                paths["object"] = Path(tmp) / "ood_object.yaml"
                paths["object"].write_text(
                    text.replace("\n    :\n", "\n    wooden_cabinet:\n")
                )
            pipeline = perturbation.BDDLCombinedPerturbator(paths)
            content = pipeline.perturb_content(
                bddl.read_text(), suite, bddl.stem, flags, seed=28
            )
            # Scene 5 maps two mugs to the same asset. Sequential replacements
            # double-prefix one type. Keep distinct instance IDs and group them
            # in one declaration (the BDDL parser overwrites repeated types).
            if " - white_white_porcelain_mug" in content:
                content = content.replace(
                    "white_porcelain_mug_1 - white_porcelain_mug",
                    "white_porcelain_mug_1 white_white_porcelain_mug_1 - white_porcelain_mug",
                ).replace("white_white_porcelain_mug_1 - white_white_porcelain_mug", "")
            return content
    finally:
        random.setstate(state)


def load_states(path):
    import torch

    # Upstream archives contain NumPy arrays. Only use trusted pinned releases.
    return torch.load(path, map_location="cpu", weights_only=False)


@contextmanager
def _preserve_rng():
    """Generated episodes seed both RNGs before constructing the environment."""
    numpy_state, python_state = np.random.get_state(), random.getstate()
    try:
        yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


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


class Robustness:
    """Use the upstream smoke evaluator's single-environment vector interface."""

    def __init__(self, suite, variant, task, bddl):
        from libero.libero.envs import robustness_perturbations as runtime

        self.runtime = runtime
        self.options = runtime.PerturbationRuntimeOptions()
        config = runtime.parse_bddl_perturbation_config(bddl)
        self.spec = runtime.infer_spec_from_config(variant, suite, task, config, bddl)

    def reset(self, env, seed):
        self.seed = seed
        self.vec = SimpleNamespace(envs=[SimpleNamespace(_env=env)])
        self.args = self.vec, self.spec, self.options
        self.static = self.runtime.apply_static_bddl_config_perturbations(*self.args)
        if self.spec.sim_lighting:
            self.runtime.apply_sim_lighting(*self.args)
        if self.spec.camera_pose:
            self.runtime.apply_camera_pose(*self.args)
        self.pending = self.spec.runtime_move

    def before_step(self, step):
        if not self.pending:
            return
        r = self.runtime
        _, name, delta, minimum = r.runtime_move_settings(self.spec, self.options)
        if r.runtime_move_trigger_status(self.vec, name, step, self.spec, self.options):
            r.move_object_xy(
                self.vec, name, delta, self.options, min_delta_norm=minimum
            )
            self.pending = False

    def pin(self):
        return self.runtime.apply_pinned_object_placements(self.vec, self.static)

    def images(self, pixels, step):
        obs = {"pixels": {k: v[None] for k, v in pixels.items()}}
        out = self.runtime.apply_case_to_observation(
            obs, self.spec, self.seed + step, self.options
        )
        return {k: v[0] for k, v in out["pixels"].items()}


def add_occluder(env, state, name):
    # The published states predate the extra free joint. Insert its reset
    # pose and velocity at MuJoCo's addresses, keeping every original DOF.
    model = env.sim.model
    joint = env.env.objects_dict[name].joints[-1]
    idx = model.joint_name2id(joint)
    q = 1 + model.jnt_qposadr[idx]
    v = 1 + model.nq + model.jnt_dofadr[idx]
    full = env.get_sim_state()
    if len(full) != len(state) + 13:
        raise ValueError("Expected one additional free joint for the occluder")
    return np.r_[
        state[:q], full[q : q + 7], state[q : v - 7], full[v : v + 6], state[v - 7 :]
    ]


class LiberoProWorld:
    def __init__(self, suite, variant, task, camera_height, camera_width):
        os.environ.setdefault("MUJOCO_GL", "egl")
        root = upstream() / "libero" / "libero"
        configure(root)
        self.temp = None
        bddl, archive = files(root, suite, variant, task)
        self.states = load_states(archive) if archive else None
        if archive is None:
            content = perturb(bddl, suite, variant)
            self.temp = tempfile.TemporaryDirectory(prefix="libero-pro-bddl-")
            bddl = Path(self.temp.name) / bddl.name
            bddl.write_text(content)
        self.resolution = [camera_width, camera_height]
        self.bddl = str(bddl)
        self.occlusion = variant == "view_occlusion"
        self.case = (
            Robustness(suite, variant, task, bddl) if variant in CASES[1:] else None
        )
        self.env = None
        self._steps = 0

    def _create(self):
        from libero.libero.envs import OffScreenRenderEnv

        return OffScreenRenderEnv(
            bddl_file_name=self.bddl,
            camera_heights=self.resolution[1],
            camera_widths=self.resolution[0],
            camera_depths=True,
        )

    @_preserve_rng()
    def reset(self, seed=0, options=None):
        if self.states is None:
            # Mirror notebooks/generate_init_states.py: capture a fresh constructor
            # state before reset. Materialize only the requested episode.
            if self.env is not None:
                self.env.close()
                self.env = None
            index = seed % GENERATED_COUNT
            np.random.seed(index)
            random.seed(index)
            self.env = self._create()
            initial = self.env.get_sim_state()
        else:
            if self.env is None:
                self.env = self._create()
            initial = self.states[seed % len(self.states)]
            # Fixture poses come from the global RNG and are not part of the saved state.
            np.random.seed(0)
        sim_env = getattr(self.env, "env", self.env)
        if hasattr(sim_env, "object_property_initializers"):
            sim_env.object_property_initializers.clear()
        self.env.reset()
        if self.occlusion:
            cfg = self.case.spec.perturbation_config["object_placement"]
            (name,) = self.case.runtime.config_name_list(cfg, "targets")
            initial = add_occluder(self.env, initial, name)
        self.env.set_init_state(initial)
        if self.case:
            self.case.reset(self.env, seed)
        self.sim_env = getattr(self.env, "env", self.env)
        settle = [0, 0, 0, 0, 0, 0, -1]
        with _skip_cameras(self.sim_env):
            for _ in range(9):
                self.env.step(settle)
                if self.case:
                    self.case.pin()
        self.raw, *_ = self.env.step(settle)
        self._dirty = bool(self.case and self.case.pin())
        self._steps = 0
        return self._observe()

    def render(self):
        if self._dirty:
            self.raw = self.sim_env._get_observations(force_update=True)
            self._dirty = False
        # Robosuite 1.4's default OpenGL convention starts at the bottom row.
        pixels = {name: self.raw[cam + "_image"] for name, cam in CAMERAS.items()}
        if self.case:
            pixels = self.case.images(pixels, self._steps)
        return {name: image[::-1].copy() for name, image in pixels.items()}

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
            if self.case:
                self.case.before_step(self._steps)
            self.raw, reward, done, _ = self.env.step(action.clip(-1, 1))
            pinned = self.case and self.case.pin()
        self._dirty = not render or bool(pinned)
        self._steps += 1
        success = bool(self.env.check_success())
        return (
            self._observe(render),
            float(reward),
            bool(done or success),
            False,
            {},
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
        if self.env is not None:
            self.env.close()
            self.env = None
        if self.temp:
            self.temp.cleanup()


def make_world(
    suite: str,
    variant: str,
    task: str,
    camera_height: int = 256,
    camera_width: int = 256,
):
    return LiberoProWorld(suite, variant, task, camera_height, camera_width)
