"""One headless RoboDojo EvalEnv per Chamber worker (main thread)."""

import importlib.util
import os
import random
import sys
import tempfile
import tomllib
import traceback
import types
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from functools import lru_cache, wraps
from pathlib import Path
from unittest.mock import patch

import numpy as np

TASK_ROOT = Path(__file__).resolve().parent / "tasks"
KEYS = (
    "left_arm_joint_state",
    "left_ee_joint_state",
    "right_arm_joint_state",
    "right_ee_joint_state",
)


@contextmanager
def _preserve_rng():
    # DescManager reseeds all three generators while binding layout descriptions.
    python_state, numpy_state = random.getstate(), np.random.get_state()
    torch = sys.modules.get("torch")
    try:
        with torch.random.fork_rng() if torch is not None else nullcontext():
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


@lru_cache
def _episode_count(task_name):
    slug = "robodojo-" + task_name.lower().replace("_", "-")
    path = TASK_ROOT / slug / "task.toml"
    meta = tomllib.loads(path.read_text())["metadata"]["chamber"]
    return meta["episode_space"]["count"]


def _instruction(raw):
    # ObsManager pairs the scene-specific goal with the public task rubric.
    detail = raw.get("extra_info", {}).get("detailed_instruction")
    return f"{raw['instruction']}\n\n{detail}" if detail else raw["instruction"]


def _checkout_root():
    checkout = os.environ.get("ROBODOJO_ROOT", "")
    if not checkout.strip():
        raise RuntimeError(
            "Set ROBODOJO_ROOT to the RoboDojo checkout containing env_cfg/arx_x5.yml."
        )
    root = Path(checkout).expanduser().resolve()
    if not (root / "env_cfg/arx_x5.yml").is_file():
        raise RuntimeError(f"Invalid ROBODOJO_ROOT {root}: missing env_cfg/arx_x5.yml.")
    return root


@contextmanager
def _curobo_preflight():
    # Probe the top-level package before Kit when visible. Kit can also add
    # import paths, so diagnose the same failure during EvalEnv setup.
    try:
        if "curobo" not in sys.modules and importlib.util.find_spec("curobo"):
            importlib.import_module("curobo")
        yield
    except LookupError as exc:
        message = str(exc).lower()
        if (
            "setuptools-scm was unable to detect version for" not in message
            or "curobo" not in message
        ):
            raise
        raise RuntimeError(
            "setuptools-scm could not detect the cuRobo version. Install cuRobo "
            "from a Git checkout with tags or set "
            "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO to the matching "
            "version in the worker environment."
        ) from exc


@lru_cache(maxsize=1)
def _app(cache_root=None):
    try:
        return _launch_app(cache_root)
    except (ImportError, RuntimeError) as exc:
        message = str(exc)
        if (
            "omni.kit.usd" not in message
            and "isaacsim.asset.importer.urdf" not in message
        ):
            raise
        raise RuntimeError(
            "Isaac Sim could not load omni.kit.usd or the URDF importer. "
            "Set ROBODOJO_EXTS to a local extension folder containing the "
            "isaacsim.asset.importer.urdf version required by Isaac Lab."
        ) from exc


def _launch_app(cache_root):
    from env.camera_manager.capture.render_sync import zero_delay_kit_args
    from isaaclab.app import AppLauncher

    gpu = os.environ.get("CHAMBER_GPU_INDEX", "0").split(",")[0]
    args = os.environ.get("ROBODOJO_KIT_ARGS", "")
    if cache_root and "--portable-root" in args:
        raise ValueError(
            "isolated shader cache conflicts with an explicit portable root"
        )
    if "--portable-root" not in args:
        args += f" --portable-root {cache_root or Path.cwd() / 'kit'}"
    if extensions := os.environ.get("ROBODOJO_EXTS"):
        args += f" --ext-folder {extensions}"
    if "--/renderer/activeGpu=" not in args:
        args += f" --/renderer/activeGpu={gpu}"
    args += " --/app/extensions/registryEnabled=0"
    flags = (
        "--enable isaacsim.replicator.behavior --enable isaacsim.sensors.camera "
        + zero_delay_kit_args()
        + " "
        + args
    )
    # Keep Chamber's --config out of Kit. Chamber already redirects fd 1 to stderr.
    with patch.object(sys, "argv", sys.argv[:1]):
        return AppLauncher(
            headless=True,
            enable_cameras=True,
            multi_gpu=False,
            device="cuda:0",
            kit_args=flags,
        ).app


class _LocalPolicy:
    """Chamber supplies actions directly. EvalEnv calls the policy on reset."""

    def __init__(self, **kwargs):
        pass

    def call(self, func_name):
        if func_name != "reset":
            raise ValueError(func_name)


def _recording(cfg, record_video):
    # Different EvalEnv releases expose different optional recorder switches.
    # Do not touch the observation capture frequency or annotators.
    for name in ("record_video", "save_video", "eval_video_log", "debug_video"):
        if isinstance(cfg.get(name), bool):
            cfg[name] = record_video


def _environment(root, task_name, app, num_envs, *, record_video=False):
    from omegaconf import OmegaConf

    # Chamber replaces WsModelClient with _LocalPolicy, so checkouts without the
    # unused XPolicyLab websocket submodule still work out of the box.
    if importlib.util.find_spec("client_server") is None:
        for mod_name in (
            "client_server",
            "client_server.ws",
            "client_server.ws.model_client",
        ):
            sys.modules.setdefault(mod_name, types.ModuleType(mod_name))
        sys.modules["client_server.ws.model_client"].WsModelClient = _LocalPolicy

    from src.eval_client import eval_env
    from task.RoboDojo.task_registry import task_config_path
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    base = root / "env_cfg"
    cfg = load_yaml(base / "arx_x5.yml")
    _recording(cfg, record_video)
    cfg.update(
        task_name=task_name,
        num_envs=num_envs,
        device_id=0,
        eval_batch=num_envs > 1,
        policy_name="chamber",
        seed=0,
    )
    parts = {k: load_yaml(base / k / f"{v}.yml") for k, v in cfg["config"].items()}
    task = task_config_path(root / "task/RoboDojo/config", task_name)
    config = OmegaConf.create(
        dict(
            **parts,
            task_env=load_yaml(task),
            eval_cfg=cfg,
            deploy_cfg={"port": 1, "policy_name": "chamber"},
        )
    )
    config.sim.scene.num_envs = num_envs
    config, count = process_config(process_randomization(config), task_name)
    config.eval_cfg.eval_num = count
    config.camera.default_frequency = cfg["observation"]["collect_freq"]
    # Tiled RGB-D readback scales with lane count. Interactive workers
    # have one lane. Keep the batched RL render products RGB-only.
    if num_envs == 1:
        config.eval_cfg.observation.vision.depth = True
        for camera in config.camera.annotator.values():
            camera.depth_capture = {"type": "distance_to_image_plane", "device": "cpu"}
    config.sim.seed = [0] * num_envs
    with patch.object(eval_env, "WsModelClient", _LocalPolicy):
        env = eval_env.create_eval_env(config, app)
    # Chamber consumes the RGB buffers directly, without EvalEnv's mp4 recorder.
    if not record_video:
        env._stream_vision = lambda env_idx, frame: None
    # Upstream TiledCaptureManager.reset() re-appends new tiled CameraViews on every
    # soft reset without destroying prior render products; initialize cameras only once.
    env.capture_manager.init_cameras = lru_cache(maxsize=1)(
        env.capture_manager.init_cameras
    )
    return env


def _cache_reward_reads(env):
    """Share reads across reward passes, invalidating before every tick and reset."""
    from env.scene_manager.objects.articulation import ArticulationObject

    layout = env.scene_manager.layout_manager
    lookups = []

    def cached(query):
        lookup = lru_cache(maxsize=None)(query)
        lookups.append(lookup)

        @wraps(query)
        def read(*args, **kwargs):
            # Predicates can transform returned coordinates in place.
            return deepcopy(lookup(*args, **kwargs))

        return read

    pose = cached(layout.get_instance_pose)
    joints = cached(ArticulationObject.get_joint_positions)

    def advance(step):
        @wraps(step)
        def run(*args, **kwargs):
            for lookup in lookups:
                lookup.cache_clear()
            return step(*args, **kwargs)

        return run

    def scoped(evaluate):
        @wraps(evaluate)
        def run(*args, **kwargs):
            with (
                patch.object(layout, "get_instance_pose", pose),
                patch.object(ArticulationObject, "get_joint_positions", joints),
            ):
                return evaluate(*args, **kwargs)

        return run

    env.sim_step = advance(env.sim_step)
    env.reset = advance(env.reset)
    manager = env.reward_manager
    manager.step = scoped(manager.step)
    manager.get_reward = scoped(manager.get_reward)


def _snapshot(vision, rig, lane, origin):
    images, depths, metadata = {}, {}, {}
    for i, name in enumerate(rig.camera_names[lane]):
        frame = vision[name]
        images[name] = frame["color"][..., :3].copy()
        h, w = images[name].shape[:2]
        if "depth" in frame:
            z = np.asarray(frame["depth"], dtype=np.float32).reshape(h, w)
            depths[name] = np.nan_to_num(z, posinf=0, neginf=0).clip(0, 10)
        # All X5 pinhole prim offsets are identity. The rig returns USD axes.
        pose = rig.get_camera_extrinsics(i, lane).copy()
        pose[:3, 1:3] *= -1
        pose[:3, 3] -= origin
        metadata[name] = {
            "width": w,
            "height": h,
            "intrinsics": rig.get_camera_intrinsics(i, lane).tolist(),
            "extrinsics": pose.tolist(),
            "convention": "cam_to_world",
            "axes": "opencv",
        }
    return {"images": images, "depths": depths, "cameras_meta": metadata}


def _at_pose(pose, target):
    # Match Chamber's measured EE tolerances and q / -q equivalence.
    q = np.asarray(pose[3:])
    norm = np.linalg.norm(q)
    return (
        norm > 1e-8
        and np.linalg.norm(pose[:3] - target[:3]) <= 0.003
        and abs(np.dot(q / norm, target[3:])) >= np.cos(0.02 / 2)
    )


class RoboDojoWorld:
    fast_exit = True

    def __init__(
        self, task_name, num_envs=1, *, isolate_shader_cache=False, record_video=False
    ):
        root = _checkout_root()
        self.task_name = task_name
        self._valid_layouts = []
        self._next_candidate = 0
        self.layout_dir = root / "Assets/Eval_Layout/RoboDojo/arx_x5/0"
        # EvalEnv builds its recorder and resume paths relative to cwd.
        # This process owns one world for its whole lifetime.
        scratch = os.getenv("CHAMBER_WORKER_SCRATCH") or tempfile.mkdtemp(
            prefix="robodojo-"
        )
        os.chdir(scratch)
        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        os.environ.setdefault("ACCEPT_EULA", "Y")
        os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "8")
        sys.dont_write_bytecode = True
        sys.path[:0] = [str(root), str(root / "XPolicyLab")]
        with ExitStack() as resources, ExitStack() as cache, _curobo_preflight():
            cache_root = None
            if isolate_shader_cache:
                from chamber.engines.isaacsim.kit import worker_shader_cache

                cache_root = cache.enter_context(
                    worker_shader_cache(
                        seed_root=os.getenv("ROBODOJO_SHADER_SEED") or None,
                        key=os.getenv("ROBODOJO_SHADER_KEY"),
                    )
                )
            self.app = _app(cache_root)

            # Kit may call os._exit(0) inside close(skip_cleanup=True). Unwind
            # env and cache first, and flush any active traceback to stderr
            # before immediate_exit hides startup failures.
            def _close_app():
                if sys.exc_info()[0] is not None:
                    traceback.print_exc(file=sys.stderr)
                    sys.stderr.flush()
                self.app.close(skip_cleanup=True)

            resources.callback(_close_app)
            resources.callback(_app.cache_clear)
            resources.enter_context(cache.pop_all())
            self.num_envs = num_envs
            self.env = _environment(
                root, task_name, self.app, num_envs, record_video=record_video
            )
            resources.callback(self.env.close)
            _cache_reward_reads(self.env)
            self._resources = resources.pop_all()
        self.pace = lambda: None

    def set_render_pacer(self, pace):
        self.pace = pace

    def reset(self, seed=0, options=None):
        return self.reset_batch([seed], options)[0]

    @_preserve_rng()
    def reset_batch(self, seeds, options=None):
        env = self.env
        if len(seeds) != self.num_envs:
            raise ValueError("expected one seed per lane")
        bank = env.seed_manager.seed_list
        if not bank:
            raise RuntimeError(
                f"No evaluation layouts for {self.task_name} in {self.layout_dir}"
            )
        count = _episode_count(self.task_name)
        slots = [int(seed) % count for seed in seeds]
        # Resolve the same prefix on every worker, even for out-of-order shards.
        # Sequential resets reuse the probe as the episode's initial state.
        ready = None
        while len(self._valid_layouts) <= max(slots):
            start = self._next_candidate
            candidates = bank[start : start + self.num_envs]
            if not candidates:
                raise RuntimeError(
                    f"{self.task_name}: exhausted {len(bank)} layouts with only "
                    f"{len(self._valid_layouts)} valid episodes (need {count})"
                )
            batch = candidates + [candidates[-1]] * (self.num_envs - len(candidates))
            valid = self._reset_layouts(batch, options)
            ready = batch
            if valid and hasattr(env, "check_support_arm_stable"):
                valid = self._check_support_motion(valid)
                ready = None
            accepted = [candidates[i] for i in valid if i < len(candidates)]
            resolved = self._valid_layouts + accepted
            if len(set(resolved)) != len(resolved):
                raise RuntimeError(
                    f"{self.task_name}: duplicate physical layout in bank"
                )
            self._valid_layouts = resolved
            self._next_candidate += len(candidates)

        layouts = [self._valid_layouts[slot] for slot in slots]
        if (
            ready != layouts
            and len(self._reset_layouts(layouts, options)) != self.num_envs
        ):
            raise RuntimeError(
                f"{self.task_name}: previously valid layouts changed: {layouts}"
            )
        return [
            dict(
                obs,
                info={"seed": seeds[i], "layout": layouts[i], "layout_index": slots[i]},
            )
            for i, obs in enumerate(self._observe())
        ]

    def _reset_layouts(self, layouts, options):
        from utils.cluttered_generator import UnStableError

        env = self.env
        try:
            env.reset(seed=layouts, options=options)
        except UnStableError:
            return []
        # EvalEnv raises only for an entirely unstable batch. In mixed batches
        # the layout manager marks rejected lanes as ended and unsuccessful.
        valid = [
            i
            for i in range(self.num_envs)
            if env.success[i] and not env.end_flag[i] and i not in env.unstable_envs
        ]
        env.run_reward()
        if hasattr(env, "get_score"):
            env.get_score()
        if getattr(env, "interact", False) and hasattr(env, "query_support_arm_traj"):
            for i in valid:
                env.query_support_arm_traj(env_idx=i)
        return valid

    def _check_support_motion(self, lanes):
        # make_kong can reject a layout only after the opponent's discard.
        # Hold the target arms still for this probe, then reset before policy use.
        env = self.env
        states = self._observe(render=False)
        holds = {
            i: dict(zip(KEYS, np.split(states[i]["proprio"], [6, 7, 13]), strict=True))
            for i in lanes
        }
        for _ in range(env.step_lim):
            pending = [i for i in lanes if not env.support_checked[i]]
            if not pending:
                break
            env.take_action_batch([holds[i] for i in pending], env_idx_list=pending)
        if any(not env.support_checked[i] for i in lanes):
            raise RuntimeError(f"{self.task_name}: support motion did not complete")
        return [i for i in lanes if i not in env.unstable_envs]

    def _observe(self, render=True):
        manager = self.env.obs_manager
        lanes = list(range(self.num_envs))
        if render:
            self.pace()
            manager.render_for_capture()
            batch = manager.get_obs(env_idx_list=lanes)
            origins = manager.robot_manager.scene.env_origins.cpu().numpy()
        else:
            with patch.object(manager, "capture_manager", None):
                batch = manager.get_obs(env_idx_list=lanes)
        result = []
        for i in range(self.num_envs):
            raw = batch[i]
            joints = np.concatenate([np.ravel(raw["state"][k]) for k in KEYS])
            # PhysX settling leaves picoradian noise at the X5 zero home pose.
            # Canonicalize only whole arms at home before the first action.
            if self.env.take_action_cnt[i] == 0:
                for arm in (joints[:6], joints[7:13]):
                    if np.all(np.abs(arm) < 1e-9):
                        arm.fill(0)
            # get_real_endpose already subtracts the lane origin (wxyz).
            arms = {
                side: {
                    "joint_positions": joints[start : start + 6].tolist(),
                    "gripper_position": float(joints[start + 6]),
                    "ee_pose": np.asarray(raw["state"][side + "_ee_pose"]).tolist(),
                }
                for side, start in (("left", 0), ("right", 7))
            }
            result.append(
                dict(
                    **(
                        _snapshot(raw["vision"], manager.camera_manager, i, origins[i])
                        if render
                        else {}
                    ),
                    robot_state={"frame": "world", "arms": arms},
                    proprio=joints.tolist(),
                    instruction=_instruction(raw),
                )
            )
        self.observations = result if render else None
        return result

    def render_snapshot(self):
        if self.observations is None:
            self._observe()
        return self.observations[0].copy()

    def render(self):
        return self.render_batch()[0]

    def render_batch(self):
        if self.observations is None:
            self._observe()
        return [obs["images"] for obs in self.observations]

    def step(self, action, render=True):
        return self.step_batch([action], render=render)[0]

    def tool_capabilities(self):
        return ["move_eef", "wait_steps"] if self.num_envs == 1 else []

    def execute_command(self, name, args, limit):
        from chamber.rollout.harnesses.tool_motion import dual_poses

        env = self.env
        limit = min(limit, env.step_lim - env.take_action_cnt[0])
        if limit <= 0 or env.end_flag[0]:
            return
        state = (self.observations or self._observe(render=False))[0]
        # A hold always starts at the measured joints, including the idle arm.
        action = np.array(state["proprio"], dtype=float)
        targets = {}
        if name == "move_eef":
            manager = env.robot_manager
            robots = {
                robot.arm_name.split("_")[0]: robot
                for robot in manager.robot_list
                if robot.type == "target"
            }
            arms = state["robot_state"]["arms"]
            for side, pose, opening in dual_poses(arms, args["arms"]):
                if side not in args["arms"]:
                    continue
                # World XYZ/WXYZ already targets link6. The TCP offset is metadata.
                ik = manager.solve_ik(target_pose=pose, env_idx=0, robot=robots[side])
                if ik["status"] == "Fail":
                    # Reject the whole command before either arm or gripper moves.
                    info = {"ik_rejected": True, "applied_steps": 0}
                    yield state, 0.0, False, False, info
                    return
                if ik["status"] != "Success":
                    raise RuntimeError(f"Unexpected RoboDojo IK status: {ik['status']}")
                start = 0 if side == "left" else 7
                action[start : start + 6] = ik["joint_value"]
                action[start + 6] = opening
                targets[side] = pose

        # 20 native 25 Hz actions allow about 4 rad at the X5 velocity limit.
        # EvalEnv handles interpolation, reward and termination inside each tick.
        ticks = 20 if targets else args["steps"]
        best = np.linalg.norm(action - state["proprio"])
        stalled = 0
        for _ in range(min(limit, ticks)):
            result = self.step(action, render=False)
            yield result
            if result[2] or result[3]:
                return
            if not targets:
                continue
            arms = result[0]["robot_state"]["arms"]
            if all(
                _at_pose(arms[side]["ee_pose"], goal) for side, goal in targets.items()
            ):
                return
            error = np.linalg.norm(action - result[0]["proprio"])
            if error < best - 1e-4:
                best, stalled = error, 0
            else:
                stalled += 1
                if stalled >= 3:
                    return

    def step_batch(self, actions, render=True):
        if len(actions) != self.num_envs:
            raise ValueError("expected one action per lane")
        active, controls = [], []
        for i, action in enumerate(actions):
            if action is None:
                continue  # The controller keeps its previous target.
            targets = np.asarray(action, dtype=float)
            if targets.shape != (14,) or not np.isfinite(targets).all():
                raise ValueError("Expected 14 finite joint and gripper targets")
            active.append(i)
            controls.append(dict(zip(KEYS, np.split(targets, [6, 7, 13]), strict=True)))
        return self._dispatch(controls, active, render)

    def _dispatch(self, controls, active, render):
        env = self.env
        if active:
            env.take_action_batch(controls, env_idx_list=active)
        if env.unstable_envs.intersection(active):
            raise RuntimeError("Unstable RoboDojo layout")
        self.observations = None
        ended = any(
            env.end_flag[i] or env.take_action_cnt[i] >= env.step_lim for i in active
        )
        obs = (
            self._observe(render)
            if render or ended or self.num_envs == 1
            else [{} for _ in range(self.num_envs)]
        )
        results = []
        for i in range(self.num_envs):
            done = bool(env.end_flag[i])
            success = done and bool(env.success[i])
            timeout = not success and env.take_action_cnt[i] >= env.step_lim
            results.append(
                (
                    obs[i],
                    float(success),
                    done and not timeout,
                    timeout,
                    {"success": success},
                )
            )
        return results

    def grade(self):
        return self.verify_batch()[0]

    def verify_lanes(self, indices):
        # The official final checks pop milestones. Exclude live siblings from
        # those checks while snapshotting lanes about to retire.
        parser = self.env.reward_manager.func_parser
        viable = parser._check_env_success
        with patch.object(
            parser, "_check_env_success", lambda i: i in indices and viable(i)
        ):
            return self.verify_batch()

    def verify_batch(self):
        env = self.env
        rewards = env.reward_manager.get_reward(final_check=True)
        scores = (
            env.reward_manager.get_score(rewards) if hasattr(env, "get_score") else None
        )
        grades = []
        for i in range(len(rewards)):
            success = bool(rewards[i] > 0.999 and env.success[i])
            score = 100.0 if success else 0.0
            if not success and scores is not None:
                score = float(scores[i])
            grades.append(
                {
                    "success": success,
                    "reward": float(np.clip(score / 100, 0, 1)),
                    "raw_score": score,
                    "steps": env.take_action_cnt[i],
                }
            )
        return grades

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
            "scale": 1.0,
            "frame": "joint",
            "rotation_rep": "joint_angles",
            "description": "Left then right, each arm followed by its gripper",
            "robot_spec": {
                "arms": {
                    side: {
                        "dof": 6,
                        "gripper": {"open": 1, "close": 0},
                        "tcp_frame": "ee",
                        # X5 robot_config.yml: gripper_bias along link6 +X.
                        "tcp_offset": [0.145, 0.0, 0.0],
                    }
                    for side in ("left", "right")
                }
            },
            "observation_spec": {
                "cameras": ["cam_head", "cam_left_wrist", "cam_right_wrist"],
                "has_depth": getattr(self, "num_envs", 1) == 1,
                "proprio_fields": fields,
            },
        }

    def close(self):
        self._resources.close()


def make_world(
    task_name: str,
    num_envs=1,
    isolation=None,
    *,
    isolate_shader_cache=False,
    record_video=False,
):
    world = RoboDojoWorld(
        task_name,
        num_envs,
        isolate_shader_cache=isolate_shader_cache,
        record_video=record_video,
    )
    if isolation is not None:
        try:
            env, scene = world.env, world.env.scene_manager
            scene.reload_env_scene = isolation.isaac_lane_reset(
                scene.reload_env_scene,
                lambda i: env.env_seeds[i],
                scene.env_roots,
                env.interactiveSceneCfg,
            )
        except BaseException:
            world.close()
            raise
    return world
