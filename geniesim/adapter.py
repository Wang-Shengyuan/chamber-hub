"""Drive the upstream Isaac PiEnv and ADER checker on Kit's main thread."""

import json
import math
import os
import random
import shutil
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import numpy as np

if __package__:
    from .score_fields import native_progress
else:  # Chamber loads adapters by filename with the dataset on sys.path.
    from score_fields import native_progress

SIDES = ("left", "right")
IMAGE_AUGMENTATIONS = ("camera_noise", "camera_occlusion", "camera_drop_frame")

# Local arm end_link -> gripper center in metres. The G2 Omnipicker adds a
# 5.37 mm connector. On 90D the fixed joint settles at 185 mm even though
# robot_fix.usda authors the uninitialized center Xform at 137.45 mm.
_CENTER_OFFSETS = {
    "G1_omnipicker": (0.0, 0.0, 0.14308),
    "G2_omnipicker": (0.0, 0.0, 0.14845),
    "G2_crsB_90d": (0.0, 0.0, 0.185),
    "arx": (0.15, 0.0, 0.0),
    "agilex": (0.0, 0.0, 0.14),
}
# Center-link axes can differ between hands even for the same translation.
_CENTER_WXYZ = {
    ("G1_omnipicker", "right"): (0.0, 0.0, 0.0, 1.0),
    ("arx", "left"): (0.5, 0.5, 0.5, 0.5),
    ("arx", "right"): (0.5, -0.5, 0.5, -0.5),
    ("agilex", "left"): (0.0, 0.0, 0.0, 1.0),
}


def _tcp_spec(model, side):
    if model == "G2_crsB_wuji":
        return {
            "tcp_frame": "ee",
            "tcp_description": (
                "EE is the arm end_link. The hand base is 0.0341 m along local +Z. "
                "Grasp location depends on finger posture. There is no fixed grasp center."
            ),
        }
    if model not in _CENTER_OFFSETS:
        # Unknown mount geometry is not a zero-length tool.
        return {"tcp_frame": "ee"}
    return {
        "tcp_frame": "ee",
        "tcp_offset": list(_CENTER_OFFSETS[model]),
        "tcp_quaternion": list(_CENTER_WXYZ.get((model, side), (1.0, 0.0, 0.0, 0.0))),
        "tcp_description": (
            "EE is end_link. Grasp center = EE position + EE rotation × local offset. "
            "Subtract the target-rotated offset to command move_eef."
        ),
    }


WUJI_FEEDBACK = (
    "gripper_position gives 20 joint angles in radians, thumb, index, middle, "
    "ring, pinky, joints 1–4 per finger."
)


@contextmanager
def _preserve_rng():
    python, numpy = random.getstate(), np.random.get_state()
    try:
        yield
    finally:
        random.setstate(python)
        np.random.set_state(numpy)


def _seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def _evidence(value, path="native_scores"):
    """Detach SDK buffers and preserve labels, validity flags and unavailable fields."""
    if isinstance(value, (np.generic, np.ndarray)):
        value = value.tolist()
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise ValueError(f"{path}: expected string keys")
        return {k: _evidence(v, f"{path}.{k}") for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_evidence(v, f"{path}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{path}: expected a finite number")
    if value is not None and type(value) not in (int, float, bool, str):
        raise ValueError(f"{path}: unsupported SDK evidence")
    return value


def native_scores(result, dispatch_count, *, valid=None):
    """Keep native metrics separate from their optional budget and weight evidence."""
    scores = dict(result["scores"])
    scores.setdefault(
        "dispatch_count",
        result.get(
            "dispatch_count", result.get("policy_dispatch_count", dispatch_count)
        ),
    )
    for key in (
        "score_schema_version",
        "weighted_scoring",
        "weighted_scoring_metric",
        "budget_evidence",
        "policy_budget_scoring",
        "agent_budget_scoring",
        "budget_scoring_error",
    ):
        if key in result:
            scores.setdefault(key, result[key])
    if valid is not None:
        scores["valid"] = valid
    return _evidence(scores)


def native_verdict(result, dispatch_count, *, valid=None):
    scores = native_scores(result, dispatch_count, valid=valid)
    if scores.get("valid") is False:
        e2e, progress = 0, 0.0
    else:
        e2e, progress = native_progress(scores)
    success = bool(e2e)
    return {
        "success": success,
        "raw_score": progress,
        "reward": 1.0 if success else progress,
        "native_scores": scores,
    }


def _environment():
    root = Path(os.environ["CHAMBER_ASSET_GENIESIM_SOURCE"])
    assets = Path(os.environ["CHAMBER_ASSET_GENIESIM_ASSETS"])
    if cache := os.getenv("CHAMBER_ASSET_GENIESIM_KIT_CACHE"):
        shutil.copytree(
            cache, "/tmp/kit/cache", ignore=shutil.ignore_patterns("app_instance_lock*")
        )
    # The OCI entrypoint normally installs the bind-mounted peers editable.
    # Their src trees and the asset package are sufficient on a read-only root.
    sys.path[:0] = [
        str(assets.parent),
        *(str(p) for p in (root / "source").glob("*/src")),
    ]
    os.environ.update(
        SIM_REPO_ROOT=str(root),
        GENIESIM_IN_CONTAINER="1",
        GENIESIM_ASSETS_PATH=str(assets),
        GENIESIM_KIT_RUNTIME_DIR="/tmp/kit",
        GENIESIM_OMNI_DOCUMENTS_DIR="/tmp/documents",
        GENIESIM_BENCHMARK_OUTPUT_ROOT="/tmp/output",
        WARP_CACHE_PATH="/tmp/warp",
        ROS_DISTRO="jazzy",
        AMENT_PREFIX_PATH="/opt/ros/jazzy",
        RMW_IMPLEMENTATION="rmw_cyclonedds_cpp",
        HUB__CACHE__PATH="/tmp/hub",
        OMNICLIENT_HUB_EXE="",
        ROS_LOCALHOST_ONLY="1",
    )
    return root, assets


def _boot(config_name):
    _environment()
    from geniesim_benchmark.utils import system_utils

    config = Path(system_utils.config_path()) / f"{config_name}.yaml"
    argv = sys.argv
    try:
        sys.argv = [
            argv[0],
            "--config",
            str(config),
            "--app.headless=true",
            "--app.enable_ros=false",
            "--benchmark.record=false",
            "--benchmark.pause_physics_during_inference=true",
            "--benchmark.infer_host=127.0.0.1:0",
            "--benchmark.output_dir=/tmp/output",
            "--/renderer/multiGpu/enabled=false",
            "--/renderer/activeGpu=0",
        ]
        from geniesim_benchmark.app import app
    finally:
        sys.argv = argv
    return app


def _transform(xyz, wxyz):
    from scipy.spatial.transform import Rotation

    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(np.roll(wxyz, -1)).as_matrix()
    matrix[:3, 3] = xyz
    return matrix


def _pose(matrix):
    from scipy.spatial.transform import Rotation

    quat = Rotation.from_matrix(matrix[:3, :3]).as_quat()
    return [*matrix[:3, 3].tolist(), *np.roll(quat, 1).tolist()]


def grasp_center_pose(arm, ee_pose):
    """World XYZ + WXYZ of the mounted center link from a parallel gripper EE."""
    tcp = _transform(arm["tcp_offset"], arm["tcp_quaternion"])
    return _pose(_transform(ee_pose[:3], ee_pose[3:]) @ tcp)


def end_link_pose(arm, center_pose):
    """Convert a desired world center-link pose to the move_eef target."""
    tcp = _transform(arm["tcp_offset"], arm["tcp_quaternion"])
    return _pose(_transform(center_pose[:3], center_pose[3:]) @ np.linalg.inv(tcp))


def _augmented(config):
    return any((config or {}).get(key, {}).get("enable") for key in IMAGE_AUGMENTATIONS)


def _cameras(raw, base, generalization, cache):
    import cv2
    from geniesim_benchmark.utils.generalization_utils import (
        apply_camera_image_augmentation,
    )

    images, depths, metadata = {}, {}, {}
    if _augmented(generalization):
        # Pixel augmentations invalidate the correspondence to rendered geometry.
        rgb = {k: np.ascontiguousarray(v[:, :, :3]) for k, v in raw["images"].items()}
        return {
            "images": apply_camera_image_augmentation(cache, rgb, generalization),
            "depths": {},
            "cameras_meta": {},
        }
    for name, rgb in raw["images"].items():
        cal = raw["calibration"][name]
        if not cal["available"] or not cal["rgb_depth_aligned"]:
            raise RuntimeError(f"Invalid calibration for {name}: {cal.get('reason')}")
        depth = np.asarray(raw["depth"][name], dtype=np.float32)
        height, width = depth.shape
        k = np.array(
            [[cal["fx"], 0, cal["cx"]], [0, cal["fy"], cal["cy"]], [0, 0, 1.0]]
        )
        distortion = np.array(cal["distortion"])
        if distortion.any():
            remap = (
                cv2.fisheye.initUndistortRectifyMap
                if "fisheye" in cal["model"]
                else cv2.initUndistortRectifyMap
            )
            maps = remap(k, distortion, np.eye(3), k, (width, height), cv2.CV_32FC1)
            rgb = cv2.remap(rgb, *maps, cv2.INTER_LINEAR)
            depth = cv2.remap(depth, *maps, cv2.INTER_NEAREST)
        images[name] = np.ascontiguousarray(rgb[:, :, :3])
        depths[name] = np.where(np.isfinite(depth) & (depth > 0), depth, np.float32(0))
        metadata[name] = {
            "width": width,
            "height": height,
            "intrinsics": k.tolist(),
            "extrinsics": (base @ cal["optical_to_frame"]).tolist(),
            "convention": "cam_to_world",
            "axes": "opencv",
        }
    return {"images": images, "depths": depths, "cameras_meta": metadata}


def _solve_arms(solver, arms, targets, base_pose, arm_base):
    """Same measured-state EEF_ABS conversion as upstream CoRobot, before dispatch."""
    from chamber.rollout.wire import InvalidActionError
    from geniesim_benchmark.utils.eef_control import eef_poses_to_joints
    from geniesim_benchmark.utils.hard_ik import IKConvergenceError

    inverse = np.linalg.inv(_transform(base_pose[:3], base_pose[3:]))
    poses = []
    seed = []
    for side in SIDES:
        seed.extend(arms[side]["joint_positions"])
        target = targets.get(side)
        ee = (
            target["position"] + target["quaternion"]
            if target
            else arms[side]["ee_pose"]
        )
        local = _pose(inverse @ _transform(ee[:3], ee[3:]))
        poses.append([local[:3] + local[4:] + [local[3]]])  # SDK takes XYZW.
    try:
        result = eef_poses_to_joints(solver, *poses, seed, "base_link", arm_base)
    except IKConvergenceError as exc:
        raise InvalidActionError("EEF target did not converge") from exc
    return dict(zip(SIDES, np.split(result[0], 2), strict=True))


class ToolControl:
    """Plan against the last exposure while paused. Submit exactly one native chunk."""

    def tool_capabilities(self):
        spec = self.action_space_info()
        tools = ["move_eef", "wait_steps"]
        if any(f["name"] == "chassis" for f in spec["fields"]):
            tools.append("move_base")
        if spec["robot_spec"]["arms"]["left"]["gripper"]["dof"] == 20:
            tools.append("set_hand")
        return tools

    def execute_command(self, name, args, limit, stop_on_success: bool | None = None):
        from chamber.rollout.harnesses.tool_motion import hand_targets

        if limit <= 0:
            return
        spec = self.action_space_info()
        fields = spec["fields"]
        start = np.array(self.tool_positions, dtype=float)
        target = start.copy()
        slices = {}
        index = 0
        for field in fields:
            slices[field["name"]] = slice(index, index + field["size"])
            index += field["size"]
        if "chassis" in slices:
            start[slices["chassis"]] = target[slices["chassis"]] = 0
        arms = spec["robot_spec"]["arms"]
        if name == "move_eef":
            solver, arm_base = self._ik()
            solved = _solve_arms(
                solver, self.tool_arms, args["arms"], self.tool_base, arm_base
            )
            for side, goal in args["arms"].items():
                target[slices[side + "_arm"]] = solved[side]
                if "gripper" in goal:
                    target[slices[side + "_gripper"]] = hand_targets(
                        arms[side]["gripper"], goal
                    )
        elif name == "set_hand":
            side = args["arm"]
            target[slices[side + "_gripper"]] = hand_targets(
                arms[side]["gripper"], args
            ).clip(-np.pi, np.pi)
        elif name == "move_base":
            target[slices["chassis"]] = [args["dx"], args["dy"], args["dyaw"]]
        # PiEnv chassis deltas are relative to the chunk head, not the previous tick.
        n = args.get(
            "steps", min(64, max(1, int(np.ceil(np.max(abs(target - start)) / 0.05))))
        )
        trajectory = np.linspace(start, target, n + 1)[1:]
        rows = trajectory[:limit]
        result = self.step_chunk(rows, stop_on_success=bool(stop_on_success))
        # Retain finger targets under contact and arm targets during subsequent holds.
        self.tool_positions = rows[result[-1]["applied_steps"] - 1].tolist()
        yield result


class World(ToolControl):
    fast_exit = True

    @_preserve_rng()
    def __init__(self, config_name):
        app = self.app = _boot(config_name)
        from geniesim_benchmark.benchmark.task_benchmark import TaskBenchmark
        from geniesim_benchmark.utils import system_utils

        cfg = app.cfg
        self.world = app.World(
            stage_units_in_meters=1,
            physics_dt=1 / cfg.app.physics_step,
            rendering_dt=1 / cfg.app.rendering_step,
        )
        if cfg.app.enable_gpu_dynamics:
            app.omni.physx.get_physx_interface().overwrite_gpu_setting(1)
            self.world.get_physics_context().enable_gpu_dynamics(flag=True)
        self.api = app.APICore(ui_builder=app.UIBuilder(world=self.world), config=cfg)
        self.api.request_render()
        self.api._startup_render_held = True
        self.world.add_physics_callback("on_physics", callback_fn=self.api.physics_step)
        self.executor = ThreadPoolExecutor(1)
        self.bench = TaskBenchmark(cfg.benchmark, self.api)
        self.bench.config_task()
        self.conf = Path(system_utils.benchmark_conf_path())
        layouts = self.conf / "llm_task" / cfg.benchmark.sub_task_name
        self.episodes = [
            (int(layout.name), index)
            for layout in sorted(
                (p for p in layouts.iterdir() if p.name.isdigit()),
                key=lambda p: int(p.name),
            )
            for index in range(len(json.loads((layout / "problems.json").read_text())))
        ]
        self.instance = None
        self._configure()

    def _run(self, fn, *args):
        # Kit must run on the main thread. The upstream environment posts work to
        # the physics and render queues from its own serial task thread.
        def call():
            self.api.resume_physics()
            try:
                return fn(*args)
            finally:
                self.api.pause_physics()

        job = self.executor.submit(call)
        while not job.done():
            if self.api.fatal_error:
                raise self.api.fatal_error
            self.app.step_world(
                self.world,
                self.api.frame_render_enabled,
                self.app.omni.timeline.get_timeline_interface(),
            )
            self.api.render_step()
        return job.result()

    def _load(self, instance):
        from geniesim_benchmark.plugins.tgs import TaskGenerator
        from geniesim_benchmark.utils.generalization_utils import update_init_env
        from geniesim_benchmark.utils.name_utils import robot_type_mapping

        b = self.bench
        args = b.args
        path = self.conf / "eval_tasks" / f"{args.task_name}.json"
        task = b.task_config = json.loads(path.read_text())
        gen = task.get("generalization", {})
        task.update(
            specific_task_name=args.task_name,
            sub_task_name=args.sub_task_name,
            language_perturbation=args.language_perturbation
            or gen.get("instruction", {}).get("enable", False),
            language_perturbation_config=args.language_perturbation_config,
        )
        self.api.sub_task_name = args.sub_task_name
        _seed(args.seed)
        generator = TaskGenerator(task)
        folder = tempfile.mkdtemp()
        generator.generate_tasks(
            save_path=folder, task_name=task["task"], gen_config=gen
        )
        task["robot"]["robot_init_pose"].update(generator.robot_init_pose)
        task["robot_cfg"] = robot_type_mapping(Path(task["robot"]["robot_cfg"]).stem)
        b.data_courier.set_robot_cfg(task["robot_cfg"])
        task["scene"]["scene_instance_id"] = instance
        file = min(Path(folder).glob("*.json"))
        b.create_env(str(file), instance)
        # The first RTX pipeline compile on a new GPU can exceed the default
        # render-queue deadline before this call even begins.
        self.api.run_on_render_loop(self.api._collect_init_physics, timeout=600)
        _seed(args.seed + instance * 1000)
        update_init_env(b.env, task, json.loads(file.read_text()))
        b.env.apply_generalization(self.api, task)
        self.instance = instance

    @_preserve_rng()
    def reset(self, seed, options=None):
        layout_index = seed % len(self.episodes)
        observation = self._run(self._reset, *self.episodes[layout_index])
        observation["info"] = {"layout_index": layout_index}
        return observation

    def _reset(self, instance, index):
        from geniesim_benchmark.benchmark.task_benchmark import get_hook_callbacks
        from geniesim_benchmark.plugins.output_system import TaskEvaluation
        from geniesim_benchmark.utils.generalization_utils import (
            apply_hdr_texture_generalization,
        )

        # ActionManager.start ignores another action with the same slot and
        # task name. Release before set_current_task parses the replacement.
        if self.instance is not None:
            self.bench.env.cancel_action("eval")
        self.camera_cache = {}
        self.callbacks = ()
        self.evaluation = None
        self.verdict = {"success": False, "raw_score": 0.0, "reward": 0.0}
        self.finished = False
        if instance != self.instance:
            self._load(instance)
        b = self.bench
        env = b.env
        _seed(b.args.seed + instance)
        hdr = b.task_config.get("generalization", {}).get("hdr_texture", {})
        if hdr.get("resample_per_episode"):
            apply_hdr_texture_generalization(
                self.api,
                b.task_config,
                seed=b.args.seed + instance * 1000,
                episode_id=index,
            )
        env.current_step = 0
        env.policy_dispatch_count = 0
        # PiEnv.reset bypasses AderEnv.reset's placeholder cleanup.
        env._placeholders = {}
        env.set_current_task(index)
        self.has_depth = not _augmented(env.get_camera_gen_config())
        self.spec["observation_spec"]["has_depth"] = self.has_depth
        env.set_depth_status(self.has_depth)
        env.set_infer_status(True)
        self.evaluation = TaskEvaluation(
            task_name=b.args.task_name,
            sub_task_name=b.args.sub_task_name,
            score_layout_name=getattr(env.task, "score_layout_name", None),
        )
        self.evaluation.start_policy_statistics(env)
        raw = env.reset()
        start, self.callbacks, _, _ = get_hook_callbacks(None)
        for callback in start:
            callback(env, None)
        env.do_eval_action()
        return self._observe(raw)

    def _configure(self):
        from geniesim_benchmark.utils.name_utils import (
            ROBOT_CONFIGS,
            robot_type_mapping,
        )

        path = self.conf / "eval_tasks" / f"{self.bench.args.task_name}.json"
        robot = json.loads(path.read_text())["robot"]
        model = robot_type_mapping(Path(robot["robot_cfg"]).stem)
        cfg = ROBOT_CONFIGS[model]
        self.fields = []
        arms = {}
        for index, side in enumerate(SIDES):
            n = len(cfg[f"{side}_arm_joints"])
            g = len(cfg["gripper_joints"]) // 2
            opened = cfg["init_gripper_open"][index] * cfg.get("gripper_scale", 1.0)
            closed = 0.0
            if model == "G2_crsB_90d":
                opened, closed = 0.0, -0.9
            gripper = {"dof": g}
            if g == 1:
                feedback = (
                    "scaled joint feedback"
                    if cfg.get("gripper_scale", 1.0) != 1.0
                    else "a joint angle in radians"
                )
                gripper.update(
                    open=opened,
                    close=closed,
                    description=f"gripper_position is {feedback} ({opened:g} open, {closed:g} closed).",
                )
            else:
                # Wuji uses direct radians, four joints per finger. Keep spread fixed.
                gripper.update(
                    open=cfg["init_gripper_open"][index * g : (index + 1) * g],
                    close=[0.0 if i % 4 == 1 else 1.0 for i in range(g)],
                    description=WUJI_FEEDBACK,
                )
            arms[side] = {
                "dof": n,
                "gripper": gripper,
                **_tcp_spec(model, side),
            }
            self.fields.append(
                {"name": f"{side}_arm", "size": n, "low": -np.pi, "high": np.pi}
            )
            bounds = sorted((opened, closed)) if g == 1 else [-np.pi, np.pi]
            self.fields.append(
                {
                    "name": f"{side}_gripper",
                    "size": g,
                    "low": bounds[0],
                    "high": bounds[1],
                }
            )
        for key in ("waist", "head"):
            if joints := cfg[f"{key}_joints"]:
                self.fields.append(
                    {"name": key, "size": len(joints), "low": -np.pi, "high": np.pi}
                )
        if robot.get("free_base"):
            self.fields.append(
                {
                    "name": "chassis",
                    "neutral": 0.0,
                    "size": 3,
                    "mode": "delta",
                    "unit": "m,m,rad",
                    "low": -np.pi,
                    "high": np.pi,
                }
            )
        self.spec = {
            "dim": sum(f["size"] for f in self.fields),
            "low": -4.0,
            "high": 4.0,
            "control_mode": "joint_abs",
            "scale": 1.0,
            "frame": "joint",
            "rotation_rep": "joint_angles",
            "fields": [{"unit": "rad", "mode": "absolute", **f} for f in self.fields],
            "robot_spec": {"arms": arms, "model": model},
            "observation_spec": {
                "cameras": ["head", "left_hand", "right_hand"],
                "proprio_fields": self.fields,
                "has_depth": True,
            },
        }

    def action_space_info(self):
        return self.spec

    def _ik(self):
        return self.bench.env.ikfk_solver, self.arm_base

    def _observe(self, raw):
        env = self.bench.env
        base = _transform(*self.api._get_link_world_pose("base_link"))
        env.cfg["label_state"](raw, env.cfg)
        states = raw["states"]
        arms = {}
        for side in SIDES:
            ee = raw["eef"][side]
            pose = base @ raw["arm_base_transform"] @ _transform(ee[:3], ee[3:7])
            grip = states[f"{side}_gripper"]
            arms[side] = {
                "joint_positions": states[f"{side}_arm"],
                "gripper_position": grip[0] if len(grip) == 1 else grip,
                "ee_pose": _pose(pose),
            }
        self.tool_positions = [float(x) for f in self.fields for x in states[f["name"]]]
        self.tool_arms, self.tool_base = arms, _pose(base)
        self.arm_base = raw["arm_base_transform"]
        return dict(
            instruction=env.task.get_instruction()[0],
            proprio=self.tool_positions,
            robot_state={"frame": "world", "base_pose": self.tool_base, "arms": arms},
            **_cameras(raw, base, env.get_camera_gen_config(), self.camera_cache),
        )

    def _score(self):
        env = self.bench.env
        self.evaluation.update_policy_statistics(env)
        self.evaluation.update_progress(env.task.task_progress)
        self.evaluation.summarize_scores()
        self.verdict = native_verdict(
            self.evaluation.result, self.evaluation.policy_dispatch_count
        )

    def step(self, action, render=True):
        return self._run(self._chunk, [action], render, False)

    def step_chunk(self, actions, stop_on_success=False):
        return self._run(self._chunk, actions, True, stop_on_success)

    def _chunk(self, actions, render, stop_on_success):
        # One submitted policy chunk is one dispatch for the upstream budget
        # monitor. Replay rows share the same mobile-base anchor.
        env = self.bench.env
        env.policy_dispatch_count += 1
        for i, action in enumerate(actions, 1):
            env.set_policy_step_info(chunk_started=i == 1, chunk_len=len(actions))
            obs, reward, done, truncated, info = self._step(
                action, render and i == len(actions)
            )
            if done or (stop_on_success and info["success"]):
                # The last checker update already supplied this verdict. A
                # second finish_on_current_frame would evaluate a later state.
                self.finished = True
                env.cancel_action("eval")
                if not obs:
                    env.set_depth_status(self.has_depth)
                    env.set_infer_status(True)
                    obs = self._observe(env.get_observation())
                break
        info["applied_steps"] = i
        return obs, reward, done, truncated, info

    def _step(self, action, render):
        env = self.bench.env
        parts = {}
        offset = 0
        for field in self.fields:
            end = offset + field["size"]
            parts[field["name"]] = list(action[offset:end])
            offset = end
        parts["arm"] = parts.pop("left_arm") + parts.pop("right_arm")
        grip = parts.pop("left_gripper") + parts.pop("right_gripper")
        parts["gripper"] = env.cfg["process_gripper_action"](grip, env.cfg)
        for callback in self.callbacks:
            callback(env, parts)
        env.set_infer_status(render)
        env.set_depth_status(render and self.has_depth)
        env.settle_due = render
        raw, done, update, _ = env.step(parts)
        if done or update:
            self._score()
        self.finished = done
        obs = self._observe(raw) if render else {}
        return (
            obs,
            self.verdict["reward"],
            done,
            False,
            {"success": self.verdict["success"]},
        )

    def _finish(self):
        env = self.bench.env
        try:
            env.finish_on_current_frame()
            self._score()
            self.finished = True
        finally:
            env.cancel_action("eval")

    def grade(self):
        if not self.finished:
            self._run(self._finish)
        return deepcopy(self.verdict)

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.app.simulation_app.close()


def make_world(config_name, backend="isaac"):
    if backend != "isaac":
        from wuji import WujiWorld

        return WujiWorld(config_name, backend, *_environment())
    return World(config_name)
