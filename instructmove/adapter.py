"""InstructMove evaluation through RoboOrchardSim's single-scene evaluator."""

import gc
import json
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

# Released PiperX URDF and Panda revolute joint limits in radians.
LIMITS = {
    "piperx": [
        (-2.618, 2.618),
        (0, 3.14),
        (-2.9671, 0),
        (-1.57, 1.57),
        (-1.57, 1.57),
        (-3.14, 3.14),
    ],
    "franka": [
        (-2.8973, 2.8973),
        (-1.7628, 1.7628),
        (-2.8973, 2.8973),
        (-3.0718, -0.0698),
        (-2.8973, 2.8973),
        (-0.0175, 3.7525),
        (-2.8973, 2.8973),
    ],
}
CAMERAS = {
    "piperx": ("static_camera", "left_hand_camera", "right_hand_camera"),
    "franka": ("ext1_camera", "ext2_camera", "wrist_camera"),
}


def _arms(robot):
    if robot == "franka":
        return {
            "arm": (
                [f"panda_joint{i}" for i in range(1, 8)],
                ["panda_finger_joint1", "panda_finger_joint2"],
                "panda_hand",
            )
        }
    return {
        side: (
            [f"{side}_joint{i}" for i in range(1, 7)],
            [f"{side}_joint7", f"{side}_joint8"],
            f"{side}_link6",
        )
        for side in ("left", "right")
    }


def _spec(robot):
    fields, bounds, arms = [], [], {}
    limits = LIMITS[robot]
    width = 0.1 if robot == "piperx" else 0.08
    for name in _arms(robot):
        prefix = "" if robot == "franka" else name + "_"
        arms[name] = {
            "dof": len(limits),
            "tcp_frame": "ee",
            "tcp_offset": [0, 0, 0.1],
            "gripper": {"open": width, "close": 0},
        }
        for key, unit, span in (
            ("arm", "rad", limits),
            ("gripper", "m", [(0, width)]),
        ):
            low, high = np.asarray(span, dtype=float).T.tolist()
            fields.append(
                {
                    "name": prefix + key,
                    "unit": unit,
                    "size": len(span),
                    "mode": "absolute",
                    "low": low,
                    "high": high,
                }
            )
            bounds.extend(span)
    low, high = np.asarray(bounds, dtype=float).T.tolist()
    return {
        "dim": len(bounds),
        "low": low,
        "high": high,
        "control_mode": "joint_abs",
        "rotation_rep": "joint_angles",
        "frame": "joint",
        "scale": 1.0,
        "fields": fields,
        "robot_spec": {"arms": arms, "model": robot},
        "observation_spec": {
            "has_depth": True,
            "cameras": list(CAMERAS[robot]),
            "proprio_fields": fields,
        },
    }


def _targets(robot, action, spec):
    row = np.asarray(action, dtype=float)
    if row.shape != (spec["dim"],) or not np.isfinite(row).all():
        raise ValueError(f"Expected {spec['dim']} finite joint and gripper targets")
    row = np.clip(row, spec["low"], spec["high"])
    values, names = [], []
    start = 0
    for joints, fingers, _ in _arms(robot).values():
        end = start + len(joints)
        q = row[end] / 2
        values.extend([*row[start:end], q, -q if robot == "piperx" else q])
        names.extend(joints + fingers)
        start = end + 1
    return values, tuple(names)


def _array(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _snapshot(sensors, origin):
    from scipy.spatial.transform import Rotation

    images, depths, metadata = {}, {}, {}
    for name, sensor in sensors.items():
        data = sensor.data
        rgb = _array(data.output["rgb"][0])[..., :3]
        h, w = rgb.shape[:2]
        images[name] = rgb.astype(np.uint8, order="C", copy=True)
        # Isaac Lab "depth" aliases distance_to_image_plane, in metres.
        z = _array(data.output["depth"][0]).reshape(h, w)
        depths[name] = np.where(np.isfinite(z) & (z > 0), z, 0).astype(np.float32)
        pose = np.eye(4)
        pose[:3, 3] = _array(data.pos_w[0]) - origin
        q = _array(data.quat_w_ros[0])
        pose[:3, :3] = Rotation.from_quat(np.roll(q, -1)).as_matrix()
        metadata[name] = {
            "width": w,
            "height": h,
            "intrinsics": _array(data.intrinsic_matrices[0]).tolist(),
            "extrinsics": pose.tolist(),
            "convention": "cam_to_world",
            "axes": "opencv",
        }
    return {"images": images, "depths": depths, "cameras_meta": metadata}


def _robot_state(robot, articulation, origin):
    q = _array(articulation.data.joint_pos[0])
    poses = _array(articulation.data.body_link_pose_w[0])
    arms, proprio = {}, []
    for side, (joints, fingers, link) in _arms(robot).items():
        positions = [float(q[articulation.joint_names.index(n)]) for n in joints]
        width = sum(abs(float(q[articulation.joint_names.index(n)])) for n in fingers)
        pose = poses[articulation.body_names.index(link)]
        arms[side] = {
            "joint_positions": positions,
            "gripper_position": width,
            "ee_pose": np.r_[pose[:3] - origin, pose[3:7]].tolist(),
        }
        proprio.extend([*positions, width])
    return {"frame": "world", "arms": arms}, proprio


def _scene_seed(task, index):
    # Evaluator.evaluate consumes ascending candidates until 100 resolve.
    # At the pinned revisions only the color task skips 100049 (carrot_007
    # has no eligible different-color distractor). Preserve random access.
    return 100000 + index + int(task == "pick_attribute" and index >= 49)


def _config(root, assets, scratch, task, robot, split, index):
    if task == "spatial_pick":
        schedule = {
            "seen": "spatial_pick_0708/sch/spatial_pick_seen_sch.json",
            "ood": "spatial_pick_0708/sch/spatial_pick_OOD_eval_sch.json",
            "legacy": "spatial_pick/sch/spatial_pick_eval.json",
        }[split]
        plan = assets / "configs/tasks" / schedule
        data = json.loads(plan.read_text())
        (group,) = data["groups"]
        if len(group["configs"]) != 100 or data["episodes_per_config"] != 1:
            raise ValueError("Expected the 100-layout InstructMove spatial schedule")
        return (plan.parent / group["configs"][index]).resolve(), group["seed"] + index

    import yaml

    folder = root / "robo_orchard_sim/benchmark/manipulation"
    filename = {
        "pick_category": "semantic_pick/configs/pick_category.yaml",
        "pick_attribute": "semantic_pick/configs/pick_attribute_v1.yaml",
        "place_a2b": "place_a2b/configs/place_a2b_v1.yaml",
    }[task]
    cfg = yaml.safe_load((folder / filename).read_text())
    # Match eval_policy._rewrite_split: unrestricted slots stay unrestricted.
    for slot in cfg["asset_configs"].values():
        if "split" in slot:
            slot["split"] = split
    if robot == "franka":
        # Alternative embodiment documented in place_a2b_v1.yaml.
        cfg["embodiment"] = {
            "type": "franka_panda",
            "initial_pos": [0.0, 0.0, 0.0],
            "init_joint_noise_std": 0.05,
        }
    path = scratch / "task.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return path, _scene_seed(task, index)


def _launch(scratch):
    import torch  # noqa: F401  # Load Torch's OpenMP runtime before Kit.
    from isaaclab.app import AppLauncher

    gpu = os.getenv("CHAMBER_GPU_INDEX", "0").split(",")[0]
    flags = os.getenv("INSTRUCTMOVE_KIT_ARGS", "")
    if "--portable-root" not in flags:
        flags += f" --portable-root {scratch / 'kit'}"
    flags += (
        f" --/renderer/activeGpu={gpu} --/renderer/multiGpu/enabled=false"
        " --/renderer/gpuEnumeration/glInterop/enabled=false"
        " --/app/updateOrder/checkForHydraRenderComplete=1000"
        " --/app/renderer/waitIdle=true --/app/hydraEngine/waitIdle=true"
        " --/crashreporter/enabled=false"
    )
    with patch.object(sys, "argv", sys.argv[:1]):
        return AppLauncher(
            headless=True,
            enable_cameras=True,
            multi_gpu=False,
            device="cuda:0",
            kit_args=flags,
        ).app


class _ExternalPolicy:
    """The evaluator calls reset once. Chamber supplies every action."""

    def reset(self):
        pass


class InstructMoveWorld:
    fast_exit = True

    def __init__(self, task, robot, split):
        self.task, self.robot, self.split = task, robot, split
        self.spec = _spec(robot)
        self.root = Path(os.environ["INSTRUCTMOVE_ROOT"]).resolve()
        self.assets = Path(os.environ["ORCHARD_ASSET"]).resolve()
        self.scratch = Path(tempfile.mkdtemp(dir=os.getenv("CHAMBER_WORKER_SCRATCH")))
        sys.path.insert(0, str(self.root))
        objects = self.assets / "OBJECTS"
        os.environ["ASSETS_DIR"] = str(objects)
        os.environ.setdefault(
            "NV_ASSET_ROOT_DIR", str(self.assets / "NVIDIA/Assets/Isaac/4.1")
        )
        self.app = _launch(self.scratch)
        from robo_orchard_sim.pipeline.evaluator.evaluator import (
            EvaluationRuntime,
            Evaluator,
            EvaluatorCfg,
        )

        prefix = "dualarm" if robot == "piperx" else "franka"
        self.evaluator = Evaluator(
            EvaluatorCfg(
                task_name=task,
                asset_root=str(objects),
                splits_path=objects / f"splits/eval_split_v2/{prefix}_task_split.yaml",
                max_steps=300,
            )
        )
        self.evaluator._runtime = EvaluationRuntime(sim_app=self.app)

    def action_space_info(self):
        return self.spec

    def reset(self, seed=0, options=None):
        self._release_scene()
        index = int(seed) % 100
        path, actual = _config(
            self.root,
            self.assets,
            self.scratch,
            self.task,
            self.robot,
            self.split,
            index,
        )
        evaluator = self.evaluator
        evaluator.cfg.task_config_path = str(path)
        task = evaluator._build_task_from_cfg(seed=actual)
        if self.robot == "piperx":
            # Upstream defaults to a process-global /tmp/IsaacLab location.
            task.embodiment.robot.template_cfg.spawn.usd_dir = str(self.scratch / "usd")
        if self.task == "spatial_pick":
            from robo_orchard_sim.ext.envs.manager_based_env import ResetEvent
            from robo_orchard_sim.ext.envs.managers.events.layout_reset import (
                LayoutResetTerm,
            )

            # f2e041e declares the base event on this term. Core 0.4 checks
            # exact identity with the Isaac subclass during subscription.
            with patch.object(LayoutResetTerm, "event_msg_type", ResetEvent):
                self.env = evaluator._open_env(task=task)
        else:
            self.env = evaluator._open_env(task=task)
        _, _, self.validator, self.instruction, _ = evaluator._prepare_episode(
            self.env, _ExternalPolicy(), actual
        )
        scene = self.env.scene
        self.origin = _array(scene.env_origins[0]).copy()
        self.articulation = scene[task.embodiment.scene_name]
        self.sensors = {n: scene["cameras/" + n] for n in CAMERAS[self.robot]}
        self.steps = 0
        self.result = None
        self.snapshot = None
        return dict(self._observe(True), info={"actual_seed": actual})

    def _observe(self, render):
        state, proprio = _robot_state(self.robot, self.articulation, self.origin)
        return dict(
            instruction=self.instruction,
            robot_state=state,
            proprio=proprio,
            **(self.render_snapshot() if render else {}),
        )

    def render_snapshot(self):
        if self.snapshot is None:
            self.env.sim.render()
            for sensor in self.sensors.values():
                sensor.update(0.0, force_recompute=True)
            self.snapshot = _snapshot(self.sensors, self.origin)
        return self.snapshot.copy()

    def render(self):
        return self.render_snapshot()["images"]

    def step(self, action, render=True):
        import torch
        from robo_orchard_sim.contracts.joint_command import UnifiedJointCommand

        values, names = _targets(self.robot, action, self.spec)
        command = UnifiedJointCommand(
            torch.tensor([values], dtype=torch.float32, device=self.env.device), names
        )
        embodiment = self.evaluator._task.embodiment
        native = embodiment.translate_joint_command_to_env_action(command)
        self.snapshot = None
        # Sensor observations are pulled explicitly on demand. Keep every
        # native physics substep, scene update, event and validator tick.
        with (
            patch.object(self.env.sim, "render", return_value=None),
            patch.object(
                self.env.observation_manager, "get_observations", return_value={}
            ),
        ):
            result = self.env.step(native)
        self.steps += 1
        self.result = self.validator.evaluate(self.env, env_idx=0)
        verdict = self.grade()
        return (
            self._observe(render),
            verdict["reward"],
            verdict["success"] or self.evaluator._extract_terminated(result),
            self.evaluator._extract_truncated(result),
            {"success": verdict["success"]},
        )

    def grade(self):
        success = self.result is not None and bool(self.result.success)
        progress = 0.0 if self.result is None else float(self.result.progress)
        return {
            "success": success,
            "raw_score": progress,
            "reward": progress,
            "steps": self.steps,
        }

    def _release_scene(self):
        # Old Isaac camera destructors detach render products by path. Drop
        # references before the next stage reuses those same paths.
        self.sensors = {}
        self.validator = self.articulation = self.env = self.snapshot = None
        self.evaluator._role_registry = None
        self.evaluator._close_env()
        gc.collect()

    def close(self):
        self._release_scene()
        self.evaluator.close()


def make_world(task, robot, split):
    return InstructMoveWorld(task, robot, split)
