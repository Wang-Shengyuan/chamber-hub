"""Single-environment Chamber adapter for RUABench's native manual SDK."""

import multiprocessing
import os
import shutil
import subprocess
import sys
import tempfile
from functools import cache, partial
from pathlib import Path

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


# Both observation and IK use the native tool link. Only the agent transforms
# a desired grasp point into an EE target. Panda is the inner pad midpoint
# (94.565–112.125 mm in panda_hand). ARX5 uses metadata.json's tcp origin.
GRASP_OFFSETS = {"panda": (0, 0, 0.103345), "arx5": (0.145, 0, 0)}
MOVE_TICKS = 60  # Three seconds at the native 20 Hz.


def _ee_description(arm):
    if arm.name == "fr3_sharpa":
        return "Palm (right_hand_C_MC). Fingertip positions depend on finger joints."
    if arm.gripper_max_width_m is None:
        palm = getattr(arm, "palm_frame", None) or "C_MC"
        return f"Wrist (link6), palm frame {palm}. Fingertips depend on finger joints."
    if arm.name == "arx5_harvest_shears":
        return "Wrist (link6) with harvest shears."
    return "panda_hand" if arm.name == "panda" else "link6"


def _pose_errors(pose, goal):
    q = np.asarray(pose[3:], float)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-8:
        raise RuntimeError("Invalid RUABench EE quaternion")
    target = np.asarray(goal["quaternion"], float)
    dot = abs(np.dot(q / norm, target / np.linalg.norm(target)))
    return (
        float(np.linalg.norm(np.subtract(pose[:3], goal["position"]))),
        float(2 * np.arccos(min(dot, 1.0))),
    )


def _seed_kit_cache(root, worker, target):
    scene = worker.rsplit("-w", 1)[0].removeprefix("ruabench-")
    source = root / f"kit-{scene}"
    if not source.is_dir():
        source = root
    # Copy only the two SDK roles. Never share writable shader databases or
    # inherit read-only modes from a frozen seed.
    for role in ("physics", "renderer"):
        if (source / role).is_dir():
            dest = target / role
            shutil.copytree(source / role, dest, copy_function=shutil.copyfile)
            for directory, _, _ in os.walk(dest):
                Path(directory).chmod(0o700)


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
        if env.get(var):
            continue
        target = Path(scratch) / name
        if key == "KIT_CACHE" and (seed := env.get("RUABENCH_SEED_CACHE_ROOT")):
            _seed_kit_cache(Path(seed), env.get("CHAMBER_WORKER_ID", ""), target)
        target.mkdir(exist_ok=True)
        env[var] = str(target)


def _planner_options():
    """Use the separate SDK planner interpreter when installed, including on FR3."""
    path = os.getenv("RUABENCH_PLANNER_PYTHON")
    if not path and (root := os.getenv("RUABENCH_ROOT")):
        candidate = Path(root) / ".venv-planner/bin/python"
        if candidate.is_file():
            path = str(candidate)
    return {"planner_python": path, "enable_planner": True} if path else {}


@cache
def _require_planner(python):
    """Check the SDK's separate interpreter once, without starting Isaac or IK."""
    message = (
        "move_eef requires the RUABench cuRobo planner. Run "
        "'bash scripts/install.sh planner' in RUABENCH_ROOT or set "
        "RUABENCH_PLANNER_PYTHON to the planner interpreter."
    )
    if not python or not Path(python).is_file() or not os.access(python, os.X_OK):
        raise RuntimeError(message)
    try:
        subprocess.run(
            [python, "-P", "-c", "import curobo"],
            check=True,
            capture_output=True,
            timeout=60,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(message) from exc


def _tool_chunk(env, payload, submit):
    """Translate only tool payloads, inside the SDK process that owns the robots."""
    from omegaconf import OmegaConf
    from ruabench.core.types import Pose

    slot = env.slots[0]
    robots = slot.world.robots
    multiple = len(robots) > 1
    commands = payload["arms"] if multiple else {next(iter(robots)): payload}
    for name, body in commands.items():
        if body.get("kind") != "ee_abs":
            continue
        robot = robots[name]
        base = Pose(**robot.description()["base_pose"])
        values = body["values"][0, 0]
        local = Pose(values[:3], values[3:]).relative_to(base)
        values[:] = [*local.position_m, *local.orientation_wxyz]
        # Dual ArmActions already installs a lazy IK factory. Single-arm
        # manual joint_abs skips it, so start the same SDK solver on demand.
        if not multiple and slot.actions.ik is None:
            config = OmegaConf.to_container(
                env.config.environment.robot.motion, resolve=True
            )
            slot.ik = slot.actions.ik = env._start_action_ik(slot, name, config)
    if multiple:
        return submit(payload)
    previous = env.action_mode
    try:
        env.action_mode = payload.pop("kind")
        return submit(payload)
    finally:
        env.action_mode = previous


def _gripper_visible(obs):
    # C-TR-01's fixed Panda wrist sees its fingers 3–6 cm away across much of
    # the lower quarter. A missing robot leaves only distant conveyor geometry.
    depth = obs["images"]["wrist"]["depth"][0]
    lower = depth[3 * len(depth) // 4 :]
    return np.count_nonzero((lower > 0) & (lower < 0.10)) > lower.size * 0.1


class _ManualTools:
    """Owner-side hooks for a single manual SDK slot, scoped to this environment."""

    pending_tool = None
    ik_rejected = False

    def reset(self, **options):
        obs, info = super().reset(**options)
        if self._offline and self.config.task_id == "C-TR-01":
            # Offline physics is paused here. observe() alone would just read
            # the same buffers, so request fresh frames at the same sim time.
            hz = self.config.environment.simulation.physics_hz
            for _ in range(3):
                if _gripper_visible(obs):
                    break
                self.renderer.wait_initial(
                    self.render_poses(),
                    sim_time_s=self.steps / hz,
                    visuals=self.render_visuals(),
                    frame_processors=self.render_frame_processors(),
                    reset_history=True,
                )
                obs = self.observe()
            if not _gripper_visible(obs):
                raise RuntimeError(
                    "C-TR-01 reset: Panda gripper missing from wrist depth after "
                    "three render retries. Check RUABENCH_SEED_CACHE_ROOT."
                )
        return obs, info

    def _submit_chunk(self, payload):
        self.pending_tool, self.ik_rejected = None, False
        if not isinstance(payload, dict) or not payload.pop("_chamber_tool", False):
            return super()._submit_chunk(payload)
        bodies = payload["arms"].values() if "arms" in payload else [payload]
        needs_ik = any(body["kind"] == "ee_abs" for body in bodies)
        keys, size = _tool_chunk(self, payload, super()._submit_chunk)
        self.pending_tool = keys[0]
        if self._offline and self.pending_tool is not None and needs_ik:
            self._prepare_ik(self.slots[0])
        return keys, size

    def _prepare_ik(self, slot):
        # Prepare all participating arms with the SDK's normal timeout and error
        # handling. Only a control boundary can activate a prepared target.
        actions = slot.actions
        actions._prepare(slot.world_state)
        while actions.pending is not None:
            actions.update(slot.world_state, control_boundary=False)
            if actions.error:
                if not self._acknowledge_ik(slot):
                    raise RuntimeError(f"RUABench action failed: {actions.error}")
                # The manual RPC always pulls one iteration before checking for
                # completion. Return the cancelled chunk without a physics tick.
                self._iterator = self._rejected_tick(self._iterator)
                return
            if actions.pending is not None and self.stop.wait(0.001):
                raise RuntimeError("RUABench stopped during IK")

    def _rejected_tick(self, physics):
        self._iterator = physics
        yield None

    def _acknowledge_ik(self, slot):
        # Match the SDK interactive bridge after the controller cancelled the
        # chunk. Only the final RPC receipt can prove physics stayed still.
        if (
            self.pending_tool is None
            or not slot.active
            or not slot.valid
            or slot.actions.error_code != "ik_no_solution"
        ):
            return False
        slot.actions.error = slot.actions.error_code = None
        self.ik_rejected = True
        return True

    def _handle_action_error(self, slot):
        if not self._acknowledge_ik(slot):
            super()._handle_action_error(slot)

    def observe(self, **options):
        from ruabench.core.types import Pose
        from ruabench.env.camera import CameraUtils

        slot = self.slots[0]
        # Late IK replies can arrive after the last action-error callback.
        if (
            self.pending_tool is not None
            and slot.actions.error
            and not self._acknowledge_ik(slot)
        ):
            raise RuntimeError(f"RUABench action failed: {slot.actions.error}")
        capture = self.capture.value or not slot.active or self.ik_rejected
        renderer = self.renderer
        try:
            if not capture:
                self.renderer = None
            obs = super().observe(**options)
        finally:
            self.renderer = renderer
        if self.ik_rejected:
            obs["ik_rejected"] = True
        # The SDK consumes these activation records immediately after observe().
        # Save the accepted IK endpoints, never the still-moving joint readings.
        if self.pending_tool is not None and not self.ik_rejected:
            obs["arm_targets"] = {
                row.get("arm_id", "arm"): row["target_positions_rad"]
                for row in self._action_records.get(self.pending_tool, ())
            }
        self.pending_tool, self.ik_rejected = None, False
        robots = slot.world.robots
        for name, robot in robots.items():
            state = obs["proprio"]
            if len(robots) > 1:
                state = state[name]
            tcp = state["tcp_pose"][0]
            base = Pose(**robot.description()["base_pose"])
            ee = base.compose(Pose(tcp[:3], tcp[3:]))
            state["ee_world"] = [*ee.position_m, *ee.orientation_wxyz]
        if not capture:
            return obs
        camera = self.config.environment.camera
        receipt = self.renderer.last["cameras"]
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


def _sensor_worker(config, mode, source, connection, parent_pid, *, render):
    from ruabench.runner.environment import RUABenchEnvironment
    from ruabench.runner.parallel import SharedReplies, environment_worker

    class ToolEnvironment(_ManualTools, RUABenchEnvironment):
        capture = render

    def create(config, *, session, **kwargs):
        return ToolEnvironment(session=session, config=config, **kwargs)

    return environment_worker(
        config,
        mode,
        source,
        connection,
        environment_override=create,
        shared_replies=SharedReplies,
        parent_pid=parent_pid,
    )


def _manual_client(config, capture):
    from adapter import _sensor_worker
    from ruabench.runner.environment import RemoteEnvironmentClient
    from ruabench.runner.parallel import RemoteEnvClient

    class ToolClient(RemoteEnvironmentClient):
        def __init__(self):
            self._remote_client = RemoteEnvClient.spawn(
                worker=partial(_sensor_worker, render=capture),
                args=(config, "joint_abs", None),
                parent_pid=os.getpid(),
            )

    return ToolClient()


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
        from ruabench.runner import resolve_episode

        self.output = tempfile.TemporaryDirectory(prefix="ruabench-")
        config = resolve_episode(
            task_id,
            difficulty=PRESETS[mode],
            output=self.output.name,
            depth=True,
            **_planner_options(),
        )
        motion = config.environment.robot.motion
        self.planner_python = motion.python if motion.device else None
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
        # The RPC serializes access. A lock would leave a named semaphore
        # behind when Chamber fast-exits the simulator worker.
        self.capture = multiprocessing.get_context("spawn").RawValue("b", True)
        self.env = _manual_client(config, self.capture)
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
                "ee_frame": _ee_description(arm),
                "tcp_description": _ee_description(arm),
            }
            if not dex and arm.name in GRASP_OFFSETS:
                arms[public]["tcp_offset"] = list(GRASP_OFFSETS[arm.name])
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
        # Called only at construction and reset. Commands never span episodes.
        self.arm_targets = {}
        self.tool_grips = {}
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
        obs, info = self.env.reset(seeds=[int(seed)])
        self.final_info = None
        self.final_observation = None
        self._limits(self.env.action_spec)
        self.steps = 0
        actual = int(info["seed"][0])
        return dict(
            self._observe(obs),
            info={"seed": actual, "actual_seed": actual, "mode": self.mode},
        )

    def _observe(self, obs):
        self.snapshot = _snapshot(obs) if obs["images"] else None
        arms = {}
        positions = []
        instruction = obs["instruction"][0]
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
            public = name if len(self.arms) > 1 else "arm"
            arms[public] = {
                "joint_positions": state["joint_position"][0].tolist(),
                "gripper_position": state[hand][0].tolist(),
                "ee_pose": state["ee_world"],
            }
            # vlm-tools only includes numeric TCP offsets from robot_spec.
            if arm.gripper_max_width_m is None:
                instruction += f" {public} EE: {_ee_description(arm)}"
        self.measured = arms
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
        result = self._send(payload, render)
        if result[-1]["applied_steps"]:
            for name, body in commands.items():
                public = name if len(commands) > 1 else "arm"
                self.arm_targets[public] = body["values"][0]
                key = (
                    "hand_positions_rad"
                    if "hand_positions_rad" in body
                    else "gripper_width_m"
                )
                self.tool_grips[public] = body[key][0]
        return result

    def tool_capabilities(self):
        _require_planner(self.planner_python)
        tools = ["wait_steps", "move_eef"]
        if all(arm.gripper_max_width_m is None for arm in self.arms.values()):
            tools.append("set_hand")
        return tools

    def _tool_payload(self, name, args, *, first):
        from chamber.rollout.harnesses.tool_motion import hand_targets

        moving = name == "move_eef"
        spec = self.action_space_info()
        fields = {f["name"]: f for f in spec["fields"]}
        goals = args.get("arms", {})
        dual = len(self.arms) > 1
        commands, grips = {}, {}
        for side, arm in self.arms.items():
            public = side if dual else "arm"
            goal = goals.get(public)
            if (moving and not goal) or (name == "set_hand" and public != args["arm"]):
                continue
            grip = spec["robot_spec"]["arms"][public]["gripper"]
            dex = "dof" in grip
            state = self.measured[public]
            prefix = f"{public}_" if dual else ""
            field = fields[prefix + "gripper"]
            fingers = self.tool_grips.get(public, state["gripper_position"])
            if name == "set_hand":
                fingers = hand_targets(grip, args, arm.hand_joint_names)
            elif goal and "gripper" in goal:
                fingers = hand_targets(grip, goal)
            fingers = np.clip(np.atleast_1d(fingers), field["low"], field["high"])
            if moving and first:
                values = goal["position"] + goal["quaternion"]
                body = {"kind": "ee_abs", "values": np.asarray([values], float)}
                if dex:
                    # IK locks the measured fingers. Apply the hand on the
                    # next joint tick, keeping the accepted arm endpoint.
                    commands[side] = body
                    continue
            elif dex and public not in self.arm_targets and name != "wait_steps":
                # A standalone hand command before any arm target.
                commands[side] = {"kind": "hand_abs", "values": fingers[None]}
                grips[public] = fingers
                continue
            else:
                field = fields[prefix + "arm"]
                values = self.arm_targets.get(public)
                if values is None:
                    values = np.clip(
                        state["joint_positions"], field["low"], field["high"]
                    )
                body = {"kind": "joint_abs", "values": np.asarray([values], float)}
            body["hand_positions_rad" if dex else "gripper_width_m"] = fingers[None]
            commands[side] = body
            grips[public] = fingers

        payload = {"arms": commands} if dual else next(iter(commands.values()))
        return dict(payload, _chamber_tool=True), grips

    def execute_command(self, name, args, limit):
        moving = name == "move_eef"
        goals = args.get("arms", {})
        hand_results = {}
        if moving:
            _require_planner(self.planner_python)
            limit = min(limit, MOVE_TICKS)
            for side, arm in self.arms.items():
                public = side if len(self.arms) > 1 else "arm"
                if arm.gripper_max_width_m is None and "gripper" in goals.get(
                    public, {}
                ):
                    hand_results[public] = {"applied": False}
        remaining = min(limit, args.get("steps", MOVE_TICKS if moving else 1))
        best, stalled = np.inf, 0
        first = True
        while remaining > 0:
            payload, grips = self._tool_payload(name, args, first=first)
            result = self._send(payload, False)
            info = result[-1]
            applied = info["applied_steps"]
            remaining -= applied
            rejected = info.get("ik_rejected", False)
            if applied and not rejected:
                self.tool_grips.update(grips)
                for public, target in grips.items():
                    if name == "set_hand" or public in hand_results:
                        hand_results[public] = {
                            "applied": True,
                            "target_rad": target.tolist(),
                            "measured_rad": self.measured[public]["gripper_position"],
                        }
            if hand_results:
                info["hands"] = hand_results.copy()
            stop = result[2] or result[3] or rejected or not applied
            if moving and not rejected:
                errors = {
                    public: _pose_errors(self.measured[public]["ee_pose"], goal)
                    for public, goal in goals.items()
                    if "ee_pose" in self.measured[public]
                }
                info["arms"] = {
                    public: {
                        "position_error_m": pos,
                        "rotation_error_rad": rot,
                        "reached": pos <= 0.003 and rot <= 0.02,
                    }
                    for public, (pos, rot) in errors.items()
                }
                if (
                    len(errors) == len(goals)
                    and goals.keys() <= self.arm_targets.keys()
                ):
                    # A wrist turn can temporarily increase Cartesian error
                    # while every joint advances toward the IK solution.
                    error = sum(
                        np.linalg.norm(
                            np.subtract(
                                self.measured[k]["joint_positions"], self.arm_targets[k]
                            )
                        )
                        for k in goals
                    )
                    if error < best - 1e-4:
                        best, stalled = error, 0
                    else:
                        stalled += 1
                    reached = all(a["reached"] for a in info["arms"].values())
                    hand_pending = any(not h["applied"] for h in hand_results.values())
                    stop |= (reached and not hand_pending) or stalled >= 5
                else:
                    # Without a confirmed endpoint only finish a queued hand action.
                    stop |= not first or not hand_results
            receipt = {}
            if "arms" in info:
                receipt["arm"] = {
                    public: {
                        **metrics,
                        "stalled": stalled >= 5 and not metrics["reached"],
                    }
                    for public, metrics in info["arms"].items()
                }
            if "hands" in info:
                receipt["hand"] = {
                    public: {"applied": bool(hand.get("applied"))}
                    for public, hand in info["hands"].items()
                }
            if receipt:
                info["receipt"] = receipt
            yield result
            if stop:
                return
            first = False

    def _send(self, payload, render):
        from chamber.rollout.wire import InvalidActionError

        if self.final_info is not None:
            return self._terminal_step(0, 0.0)
        self.capture.value = render
        try:
            obs, reward, done, timeout, info = self.env.step(payload)
        finally:
            self.capture.value = True
        chunk = info["chunk"]
        applied = int(chunk["executed_actions"][0])
        self.steps += applied
        if done[0] or timeout[0]:
            self._finish()
            return self._terminal_step(applied, float(reward[0]))
        rejection = {}
        if obs.get("ik_rejected"):
            elapsed = chunk.get("elapsed_sim_time_s")
            # A structured rejection requires fresh proprioception for the
            # worker. A pre-motion refusal without a snapshot is retryable.
            if (
                not applied
                and elapsed is not None
                and elapsed[0] == 0
                and "proprio" not in obs
            ):
                raise InvalidActionError("EEF target has no accepted IK solution")
            if elapsed is None or not np.isfinite(elapsed[0]) or elapsed[0] < 0:
                self._observe(obs)
                raise RuntimeError("IK rejection with unknown physics advancement")
            rejection = {"ik_rejected": True, "elapsed_sim_time_s": float(elapsed[0])}
        elif not applied:
            raise RuntimeError("RUABench returned no executed action or rejection")
        elif "arm_targets" in obs:
            if not obs["arm_targets"]:
                raise RuntimeError(
                    "RUABench executed a tool tick without an arm target"
                )
            self.arm_targets.update(obs["arm_targets"])
        return (
            self._observe(obs),
            float(reward[0]),
            bool(done[0]),
            bool(timeout[0]),
            {
                "success": bool(info["success"][0]),
                "applied_steps": applied,
                **rejection,
            },
        )

    def _finish(self):
        if self.final_info is None:
            obs, _, done, timeout, self.final_info = self.env.finish()
            self.final_done, self.final_timeout = bool(done[0]), bool(timeout[0])
            self.final_observation = self._observe(obs) if obs else {}

    def _terminal_step(self, applied, reward):
        # Blind-eval budget ticks belong to Chamber. A frozen SDK never moves
        # or delivers terminal reward twice, even after an explicit finish.
        return (
            self.final_observation,
            reward,
            self.final_done,
            self.final_timeout,
            {"success": bool(self.final_info["success"][0]), "applied_steps": applied},
        )

    def grade(self):
        self._finish()
        success = bool(self.final_info["success"][0])
        score = float(self.final_info["score"][0])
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
