"""RoboTwin 2.0 qpos evaluation, one simulator per Chamber worker."""

import gc
import hashlib
import inspect
import json
import os
import random
import sys
import weakref
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from functools import partial
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml


@contextmanager
def _assets(root):
    # Upstream resolves meshes and textures relative to the process cwd.
    previous = Path.cwd()
    os.chdir(root)
    try:
        yield
    finally:
        os.chdir(previous)


def _yaml(path):
    return yaml.safe_load(path.read_text())


def _accepts(method, name):
    # **kwargs alone is not evidence that an upstream version honors an option.
    try:
        param = inspect.signature(method).parameters.get(name)
    except (TypeError, ValueError):
        return False
    return param is not None and param.kind in (
        param.KEYWORD_ONLY,
        param.POSITIONAL_OR_KEYWORD,
    )


def _clutter_guard(task):
    """Some releases add table bias to shared list defaults in place."""
    method = inspect.getattr_static(task, "get_cluttered_table", None)
    if not inspect.isfunction(method):
        return None
    try:
        signature = inspect.signature(method)
    except (TypeError, ValueError):
        return None
    ranges = {
        name: param.default
        for name, param in signature.parameters.items()
        if name in ("xlim", "ylim", "zlim") and isinstance(param.default, list)
    }
    if not ranges:
        return None

    def guarded(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        for name, default in ranges.items():
            if name not in bound.arguments:
                bound.arguments[name] = default.copy()
        return method(*bound.args, **bound.kwargs)

    return guarded


class _SceneFactories:
    """Local facade for the base task's SAPIEN import during setup only.

    Only reuse a single default-constructed pair. Forward everything else,
    including scene construction, to the original runtime.
    """

    def __init__(self, module, pair):
        self.module = module
        self.pair = pair
        self.created = {}
        self.compatible = True

    def __getattr__(self, name):
        return getattr(self.module, name)

    def _make(self, name, args, kwargs):
        if args or kwargs or name in self.created:
            self.compatible = False
            if self.pair:
                raise RuntimeError("SAPIEN constructor changed")
        value = (
            self.pair[name]
            if self.pair
            else getattr(self.module, name)(*args, **kwargs)
        )
        self.created[name] = value
        return value

    def Engine(self, *args, **kwargs):
        return self._make("Engine", args, kwargs)

    def SapienRenderer(self, *args, **kwargs):
        return self._make("SapienRenderer", args, kwargs)

    def handles(self, env):
        if (
            self.compatible
            and len(self.created) == 2
            and self.created["Engine"] is getattr(env, "engine", None)
            and self.created["SapienRenderer"] is getattr(env, "renderer", None)
        ):
            return self.created
        return None


def _lazy_robot(robot):
    """Defer only the pinned MPlib setup. Even qpos may need TOPP at first use."""

    class JointRobot(robot):
        def set_planner(self, *args, **kwargs):
            self._pending_planner = (args, kwargs)

        def __getattribute__(self, name):
            if name in ("left_planner", "right_planner", "left_mplib", "right_mplib"):
                pending = vars(self).pop("_pending_planner", None)
                if pending is not None:
                    args, kwargs = pending
                    super().set_planner(*args, **kwargs)
            return super().__getattribute__(name)

    return JointRobot


@contextmanager
def _ee_plan_guard(env, requested=("left", "right")):
    """Report each native plan without exposing planner logs or scene details."""
    planning = {}

    def plan_or_hold(side, plan, *args, **kwargs):
        feedback = planning[side] = {"requested": side in requested}
        try:
            result = plan(*args, **kwargs)
        except RuntimeError as exc:
            # MPlib 0.2.1 raises this when TOPPRA cannot time the path.
            if str(exc) != "Fail to parameterize path":
                raise
            feedback["status"] = "toppra_failed"
            return {"status": "Fail"}
        status = result["status"]
        if status != "Success":
            if status.startswith("IK"):
                feedback["status"] = "ik_failed"
            elif status.startswith("RRT"):
                feedback["status"] = "rrt_failed"
            else:
                feedback["status"] = "planning_failed"
            return result
        # Unlike qpos, EE interpolation divides by both successful path lengths
        # even when one arm is already at its target.
        if side not in requested or result["position"].shape[0] == 0:
            feedback["status"] = "held" if side not in requested else "empty_path"
            return dict(result, status="Fail")
        feedback["status"] = "success"
        return result

    robot = getattr(env, "robot", None)
    with ExitStack() as scope:
        for side in ("left", "right"):
            name = f"{side}_plan_path"
            plan = getattr(robot, name, None)
            if plan is not None:
                scope.enter_context(
                    patch.object(robot, name, partial(plan_or_hold, side, plan))
                )
        yield planning


@contextmanager
def _selected_rig(rig, names):
    """Legacy get_obs reads the rig lists directly. Restore them even on failure."""
    with ExitStack() as scope:
        if names is not None:
            pairs = list(
                zip(rig.static_camera_name, rig.static_camera_list, strict=True)
            )
            keep = [(n, c) for n, c in pairs if n in names]
            if len(keep) != len(pairs):
                scope.enter_context(
                    patch.object(rig, "static_camera_name", [n for n, _ in keep])
                )
                scope.enter_context(
                    patch.object(rig, "static_camera_list", [c for _, c in keep])
                )
                if hasattr(rig, "static_camera_num"):
                    scope.enter_context(
                        patch.object(rig, "static_camera_num", len(keep))
                    )
            if not {"left_camera", "right_camera"}.intersection(names):
                scope.enter_context(patch.object(rig, "collect_wrist_camera", False))
        yield


_SEED_RANGE = (0, 2**32 - 1)
_TCP_OFFSET_M = 0.12


@contextmanager
def _scene_rng():
    # setup_demo seeds NumPy and torch in addition to Python's random module.
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    torch = sys.modules.get("torch")
    try:
        with torch.random.fork_rng() if torch is not None else nullcontext():
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _object_name(model):
    prefix, _, name = model.partition("_")
    if not prefix.isdecimal():
        name = model
    return {
        "toycar": "toy car",
        "rubikscube": "Rubik's cube",
        "playingcards": "playing cards",
        "woodenblock": "wooden block",
    }.get(name, name.replace("_", " ").replace("-", " "))


def _seed_range(bounds, parent=_SEED_RANGE):
    if (
        not isinstance(bounds, (list, tuple))
        or len(bounds) != 2
        or any(type(i) is not int for i in bounds)
        or not parent[0] <= bounds[0] <= bounds[1] <= parent[1]
    ):
        raise ValueError(
            f"allowed_seed_range must be inclusive [lo, hi] within {parent}"
        )
    return tuple(bounds)


class RoboTwinWorld:
    def __init__(
        self,
        task_name,
        config_name,
        *,
        cameras=None,
        include_depth=True,
        reuse_renderer=False,
        lazy_planner=False,
        allowed_seed_range: list[int] | tuple[int, int] | None = None,
        scene_seeds: list[int] | tuple[int, ...] | None = None,
    ):
        self.allowed_seed_range = (
            _SEED_RANGE
            if allowed_seed_range is None
            else _seed_range(allowed_seed_range)
        )
        self.scene_seeds = None
        self.scene_plan = {"source": "raw"}
        if scene_seeds is not None:
            lo, hi = self.allowed_seed_range
            if (
                not isinstance(scene_seeds, (list, tuple))
                or not scene_seeds
                or any(type(s) is not int or not lo <= s <= hi for s in scene_seeds)
            ):
                raise ValueError(f"scene_seeds must contain integers in [{lo}, {hi}]")
            if len(set(scene_seeds)) != len(scene_seeds):
                raise ValueError("scene_seeds must be unique")
            self.scene_seeds = tuple(scene_seeds)
            # Identify a fixed list across workers without claiming that an
            # arbitrary caller-provided list passed expert screening.
            payload = json.dumps(self.scene_seeds, separators=(",", ":")).encode()
            self.scene_plan = {
                "source": "manifest",
                "count": len(self.scene_seeds),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        self.root = (
            Path(os.getenv("ROBOTWIN_ROOT", "/opt/RoboTwin")).expanduser().resolve()
        )
        if not (self.root / "envs/_base_task.py").is_file():
            raise FileNotFoundError(
                "Set ROBOTWIN_ROOT to the RoboTwin 2.0 checkout with assets"
            )
        if not task_name.isidentifier() or not config_name.isidentifier():
            raise ValueError("Expected RoboTwin task and config names")
        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))
        with _assets(self.root):
            self.task = getattr(import_module(f"envs.{task_name}"), task_name)
        self._clutter = _clutter_guard(self.task)
        configs = self.root / "task_config"
        args = _yaml(configs / f"{config_name}.yml")
        if args["embodiment"] != ["aloha-agilex"]:
            raise ValueError("Expected the dual-arm aloha-agilex embodiment")
        robot = _yaml(configs / "_embodiment_config.yml")["aloha-agilex"]["file_path"]
        for side in ("left", "right"):
            args[f"{side}_robot_file"] = robot
            args[f"{side}_embodiment_config"] = _yaml(self.root / robot / "config.yml")
        camera = args["camera"]
        types = {
            item["name"]: item["type"]
            for item in args["left_embodiment_config"]["static_camera_list"]
            if item["name"] != "head_camera"
        }
        if camera["collect_head_camera"]:
            types["head_camera"] = camera["head_camera_type"]
        if camera["collect_wrist_camera"]:
            for side in ("left", "right"):
                types[f"{side}_camera"] = camera["wrist_camera_type"]
        sizes = _yaml(configs / "_camera_config.yml")
        self.resolution = {
            name: [sizes[t]["w"], sizes[t]["h"]] for name, t in types.items()
        }
        self.cameras = None if cameras is None else tuple(cameras)
        if self.cameras is not None:
            if not self.cameras or not set(self.cameras).issubset(types):
                raise ValueError(
                    "Expected a nonempty subset of configured RoboTwin cameras"
                )
            self.resolution = {n: self.resolution[n] for n in self.cameras}
        self.include_depth = include_depth
        if not include_depth and "data_type" in args:
            args["data_type"]["depth"] = False
        self.reuse_renderer = reuse_renderer
        self.lazy_planner = lazy_planner
        self._handles = None
        self._pid = os.getpid()
        args.update(
            task_name=task_name,
            task_config=config_name,
            dual_arm_embodied=True,
            eval_mode=True,
            render_freq=0,
            collect_data=False,
            eval_video_log=False,
        )
        self.args = args
        self.env = None

    def _setup(self, seed):
        random.seed(seed)
        self.env = self.task()
        base = sys.modules.get("envs._base_task")
        runtime = getattr(base, "sapien", None)
        robot = getattr(base, "Robot", None)
        args = (
            deepcopy(self.args)
            if self.reuse_renderer or self.lazy_planner
            else self.args
        )
        factories = None
        with _assets(self.root), ExitStack() as scope:
            if self._clutter is not None:
                clutter = partial(self._clutter, self.env)
                scope.enter_context(
                    patch.object(self.env, "get_cluttered_table", clutter)
                )
            if self.reuse_renderer and runtime is not None:
                factories = _SceneFactories(runtime, self._handles)
                scope.enter_context(patch.object(base, "sapien", factories))
            if self.lazy_planner and args.get("action_mode", "qpos") == "qpos":
                setter = getattr(robot, "set_planner", None)
                if _accepts(self.env.setup_demo, "lazy_planner"):
                    args["lazy_planner"] = True
                elif getattr(setter, "__name__", "") == "_pilot_set_planner":
                    scope.enter_context(patch.object(base, "Robot", _lazy_robot(robot)))
            self.env.setup_demo(now_ep_num=0, seed=seed, is_test=True, **args)
        self._handles = factories.handles(self.env) if factories else None
        self._obs_kwargs = {}
        if self.cameras is not None and _accepts(self.env.get_obs, "cameras"):
            self._obs_kwargs["cameras"] = self.cameras
        if not self.include_depth and _accepts(self.env.get_obs, "include_depth"):
            self._obs_kwargs["include_depth"] = False

    def plan_scene_seeds(self, start: int, count: int = 100) -> list[int]:
        """Screen one increasing candidate stream per task and difficulty."""
        from envs.utils.create_actor import UnStableError

        lo, hi = self.allowed_seed_range
        if type(start) is not int or not lo <= start <= hi:
            raise ValueError(f"start must be an integer in [{lo}, {hi}]")
        if type(count) is not int or count <= 0:
            raise ValueError("count must be a positive integer")
        self.close()
        accepted = []
        # Match eval_policy_xpolicylab's bound on expert attempts.
        stop = min(hi + 1, start + max(count * 50, 20))
        for candidate in range(start, stop):
            with _scene_rng(), _assets(self.root):
                try:
                    self._setup(candidate)
                    self.env.play_once()
                    if self.env.plan_success and self.env.check_success():
                        accepted.append(candidate)
                except UnStableError:
                    continue
                finally:
                    self.close()
            if len(accepted) == count:
                return accepted
        raise RuntimeError(
            f"Only {len(accepted)}/{count} valid scenes in [{start}, {stop - 1}]"
        )

    def reset(self, seed=0, options=None):
        from envs.utils.create_actor import UnStableError

        options = options or {}
        if self.scene_seeds is None:
            scene_seed = options.get("scene_seed", seed)
        else:
            if "scene_seed" in options:
                raise ValueError("scene_seed cannot override a fixed scene_seeds plan")
            if type(seed) is not int or not 0 <= seed < len(self.scene_seeds):
                raise ValueError("seed must index the scene_seeds plan")
            scene_seed = self.scene_seeds[seed]
        lo, hi = _seed_range(
            options.get("allowed_seed_range", self.allowed_seed_range),
            self.allowed_seed_range,
        )
        if type(scene_seed) is not int or not lo <= scene_seed <= hi:
            raise ValueError(f"scene_seed must be an integer in [{lo}, {hi}]")
        # Never borrow a neighbour's scene, including on independent workers.
        self._release_scene(keep_renderer=self.reuse_renderer)
        while True:
            try:
                with _scene_rng():
                    self._setup(scene_seed)
                    return self._first_observation(seed, scene_seed)
            except UnStableError:
                self.close()
                raise
            except Exception:
                self.close()
                if not (self.reuse_renderer or self.lazy_planner):
                    raise
                # Retry this seed once, including first-frame failures.
                self.reuse_renderer = self.lazy_planner = False

    def _first_observation(self, seed, actual):
        # Three graders read scene metadata normally set by the expert's play_once.
        # Reproduce only its initial pose tests, without executing expert actions.
        from envs.utils import ArmTag, get_face_prod

        env = self.env
        if env.task_name == "open_laptop":
            face = get_face_prod(env.laptop.get_pose().q, [1, 0, 0], [1, 0, 0])
            env.arm_tag = ArmTag("left" if face > 0 else "right")
        elif env.task_name in ("place_object_scale", "put_object_cabinet"):
            position = env.object.get_pose().p
            env.arm_tag = ArmTag("right" if position[0] > 0 else "left")
            if env.task_name == "put_object_cabinet":
                env.origin_z = position[2]
        obs = self._observe()
        info = {
            "task_name": self.args["task_name"],
            "seed": seed,
            "requested_seed": seed,
            "scene_seed": actual,
            "config_name": self.args["task_config"],
        }
        if env.task_name in ("place_a2b_left", "place_a2b_right"):
            info["A"] = str(env.selected_modelname_A)
            info["B"] = str(env.selected_modelname_B)
            side = env.task_name.rsplit("_", 1)[1]
            obs["instruction"] = (
                f"Place the {_object_name(info['A'])} to the {side} "
                f"of the {_object_name(info['B'])}."
            )
        obs["info"] = info
        return obs

    def _observe(self):
        self.images = None
        return dict(**self.render_snapshot(), **self._state())

    def _state(self):
        robot = self.env.robot
        joints, arms = [], {}
        for side in ("left", "right"):
            q = getattr(robot, f"get_{side}_arm_real_jointState")()
            # RoboTwin appends the commanded opening even in "real" jointState.
            # Keep the native 14-D proprio contract and read both slides directly.
            entity = getattr(robot, f"{side}_entity")
            active = entity.get_active_joints()
            positions = entity.get_qpos()
            fingers = getattr(robot, f"{side}_gripper")
            joints.extend(q)
            arms[side] = {
                "joint_positions": q[:-1],
                "gripper_position": [
                    float(positions[active.index(joint)]) for joint, _, _ in fingers
                ],
                "gripper_command": float(q[-1]),
                "ee_pose": getattr(robot, f"get_{side}_ee_pose")(),
            }
        return {
            "proprio": np.asarray(joints, dtype=float).tolist(),
            "robot_state": {"frame": "world", "arms": arms},
        }

    def render_snapshot(self):
        images = self.render()
        return {
            "images": images,
            "depths": self.depths,
            "cameras_meta": self.cameras_meta,
        }

    def render(self):
        if self.images is not None:
            return self.images.copy()
        subset = self.cameras if "cameras" not in self._obs_kwargs else None
        capture = _selected_rig(self.env.cameras, subset) if subset else nullcontext()
        with _assets(self.root), capture:
            raw = self.env.get_obs(**self._obs_kwargs)
        self.images = {
            name: np.ascontiguousarray(camera["rgb"])
            for name, camera in raw["observation"].items()
            if "rgb" in camera and (self.cameras is None or name in self.cameras)
        }
        if self.cameras is not None and set(self.images) != set(self.cameras):
            self.images = None
            raise ValueError("RoboTwin did not return all requested cameras")
        # get_obs has already taken the pictures and queried the CV matrices.
        # Read the same exposure's GL position buffer before any scene update.
        if self.include_depth:
            rig = self.env.cameras
            cameras = dict(
                zip(rig.static_camera_name, rig.static_camera_list, strict=True)
            )
            if rig.collect_wrist_camera:
                cameras.update(
                    left_camera=rig.left_camera, right_camera=rig.right_camera
                )
        self.depths, self.cameras_meta = {}, {}
        for name, rgb in self.images.items():
            camera = raw["observation"][name]
            if self.include_depth:
                position = cameras[name].get_picture("Position")
                self.depths[name] = np.ascontiguousarray(
                    -position[:, :, 2], dtype=np.float32
                )
            # SAPIEN 3.0b1 returns a 3x4 OpenCV transform.
            extrinsics = np.eye(4)
            extrinsics[:3] = camera["extrinsic_cv"][:3]
            self.cameras_meta[name] = {
                "width": rgb.shape[1],
                "height": rgb.shape[0],
                "intrinsics": camera["intrinsic_cv"].tolist(),
                "extrinsics": extrinsics.tolist(),
                "convention": "world_to_cam",
                "axes": "opencv",
            }
        return self.images.copy()

    def step(self, action, render=True):
        qpos = np.asarray(action, dtype=float)
        if qpos.shape != (14,) or not np.isfinite(qpos).all():
            raise ValueError("Expected 14 finite joint and gripper targets")
        return self._take(qpos, "qpos", render)

    def tool_capabilities(self):
        return ["move_eef", "wait_steps"]

    def execute_command(self, name, args, limit):
        from chamber.rollout.harnesses.tool_motion import dual_poses

        if name == "wait_steps":
            # jointState reads drive targets. Failed plans leave these untouched,
            # while grippers can still advance independently during a failed move.
            robot = getattr(self.env, "robot", None)
            hold = (
                robot.get_left_arm_jointState() + robot.get_right_arm_jointState()
                if robot is not None
                else self._state()["proprio"]
            )
            for _ in range(min(limit, args["steps"])):
                yield self.step(hold, render=False)
            return
        # dual_poses uses the opening for omitted grippers, never finger qpos.
        arms = {
            side: dict(
                arm,
                gripper_position=arm.get("gripper_command", arm["gripper_position"]),
            )
            for side, arm in self._state()["robot_state"]["arms"].items()
        }
        row = []
        for _, pose, opening in dual_poses(arms, args["arms"]):
            row.extend([*pose, opening])
        yield self._take(np.asarray(row), "ee", False, requested=args["arms"])

    def _take(self, qpos, action_type, render, *, requested=None):
        with _assets(self.root):
            # Native interpolation latches eval_success. The harness controls
            # which parts of the transition are visible to a blind policy.
            guard = (
                _ee_plan_guard(self.env, requested)
                if action_type == "ee"
                else nullcontext()
            )
            with guard as planning:
                self.env.take_action(qpos, action_type=action_type)
            self.images = None
            obs = self._observe() if render else self._state()
            result = self.grade()
        success = result["success"]
        timeout = not success and result["steps"] >= self.env.step_lim
        info = {"success": success}
        if planning:
            info["receipt"] = {"planning": planning}
            if any(
                p["requested"] and p["status"] == "ik_failed" for p in planning.values()
            ):
                info["ik_rejected"] = True
        return obs, result["reward"], success, timeout, info

    def grade(self):
        success = bool(
            getattr(self.env, "eval_success", False) or self.env.check_success()
        )
        return {
            "success": success,
            "reward": float(success),
            "steps": self.env.take_action_cnt,
            "native_scores": {"scene_plan": self.scene_plan.copy()},
        }

    def action_space_info(self):
        fields = []
        for side in ("left", "right"):
            fields.extend(
                [
                    {
                        "name": f"{side}_arm",
                        "size": 6,
                        "unit": "rad",
                        "mode": "absolute",
                        "low": -np.pi,
                        "high": np.pi,
                        "description": "Joint targets 1–6",
                    },
                    {
                        "name": f"{side}_gripper",
                        "size": 1,
                        "unit": "normalized",
                        "mode": "absolute",
                        "low": 0.0,
                        "high": 1.0,
                        "description": "Commanded opening (0 closed, 1 open)",
                    },
                ]
            )
        return {
            "dim": 14,
            "low": -np.pi,
            "high": np.pi,
            "fields": fields,
            "control_mode": "joint_abs",
            "frame": "joint",
            "rotation_rep": "joint_angles",
            "scale": 1.0,
            "robot_spec": {
                "arms": {
                    side: {
                        "dof": 6,
                        "gripper": {"open": 1, "close": 0},
                        "tcp_frame": "ee",
                        "tcp_offset": [_TCP_OFFSET_M, 0, 0],
                        "tcp_description": (
                            f"The grasp center is {_TCP_OFFSET_M} m along the EE's "
                            "local +X axis from the reported and commanded EE pose."
                            " gripper_position gives the two measured finger slide "
                            "positions in metres. gripper_command is the commanded "
                            "opening (0 closed, 1 open)."
                        ),
                    }
                    for side in ("left", "right")
                }
            },
            "description": "Left then right, each arm followed by its gripper",
            "observation_spec": {
                "cameras": list(getattr(self, "resolution", {})),
                "resolution": getattr(self, "resolution", None),
                "has_depth": getattr(self, "include_depth", True),
                "proprio_fields": fields,
                "description": "Variable-duration joint trajectories at a 250 Hz physics rate.",
            },
        }

    def _release_scene(self, *, keep_renderer):
        handles, self._handles = self._handles, None
        self.images, self.depths, self.cameras_meta = {}, {}, {}
        if self.env is None:
            return
        env, self.env = self.env, None
        scene = None
        if keep_renderer and handles and self._pid == os.getpid():
            try:
                scene = weakref.ref(env.scene)
            except (AttributeError, TypeError):
                pass  # No proof of scene disposal: use fresh constructors.
        try:
            env.close_env()
        finally:
            del env
            gc.collect()
        if scene is not None and scene() is None:
            self._handles = handles

    def close(self):
        self._release_scene(keep_renderer=False)


def make_world(
    task_name: str,
    config_name: str = "demo_clean",
    *,
    cameras=None,
    include_depth=True,
    reuse_renderer=False,
    lazy_planner=False,
    allowed_seed_range: list[int] | tuple[int, int] | None = None,
    scene_seeds: list[int] | tuple[int, ...] | None = None,
):
    return RoboTwinWorld(
        task_name,
        config_name,
        cameras=cameras,
        include_depth=include_depth,
        reuse_renderer=reuse_renderer,
        lazy_planner=lazy_planner,
        allowed_seed_range=allowed_seed_range,
        scene_seeds=scene_seeds,
    )
