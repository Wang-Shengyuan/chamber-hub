"""Native Mind2Act Mini World, one Kit application per Chamber worker."""

import os
import shlex
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np


class Mind2ActWorld:
    # Let Chamber flush the worker response and exit without tearing down Kit.
    fast_exit = True
    app = sim = scene = None

    def __init__(self, task_name, difficulty):
        from mind2act_eval.mini_layouts import catalogue

        self.root = Path(os.environ["MIND2ACT_ASSETS"]).resolve()
        self.layouts = {
            (r["mode"], r["pair_index"]): r
            for r in catalogue().values()
            if r["task_id"] == task_name and r["difficulty"] == difficulty
        }
        if len(self.layouts) != 30:
            raise ValueError((task_name, difficulty))
        self.work = tempfile.TemporaryDirectory(prefix="mind2act-")

    def _release(self):
        if self.scene is not None:
            self.scene.close()
            self.scene = None
        if self.sim is not None:
            self.sim.prepare_for_os_exit()
            from isaacsim.core.api import World

            World.clear_instance()
            self.robot = self.sim = None

    def reset(self, seed=0, options=None):
        from mind2act_eval.budgets import task_policy_limits
        from mind2act_eval.contracts import BuildContext
        from mind2act_eval.internal import (
            _episode_assets,
            _material_search_asset_ids,
            read_spec,
        )
        from mind2act_eval.robot import X5Robot
        from mind2act_eval.sim import IsaacSimulator
        from mind2act_eval.sim.material_closure import (
            configure_mdl_search,
            verify_native_mdl_search,
        )
        from mind2act_eval.sim.station_deployment import prepare_open_station
        from mind2act_eval.tasks.catalog import load_task
        from mind2act_eval.variations import (
            VariationSession,
            configure_material_search,
            resolve,
        )

        self._release()
        layout = int(seed) % 30
        mode = "clean" if layout < 15 else "random"
        row = self.layouts[mode, layout % 15]
        spec = self.spec = read_spec(self.root / row["spec_path"])
        self.limit = task_policy_limits(spec, "e2e")[0]["physics_ticks"]
        assets = _episode_assets(spec, SimpleNamespace(asset_root=self.root))
        output = Path(tempfile.mkdtemp(dir=self.work.name))
        ids = _material_search_asset_ids(spec)
        receipt = configure_mdl_search(assets, ids) if ids else None
        variation = None
        if mode == "random":
            receipt = configure_material_search(spec, assets, ids) or receipt
            variation = VariationSession(resolve(spec, assets))
        gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
        argv = sys.argv[:1] + shlex.split(os.getenv("MIND2ACT_KIT_ARGS", ""))
        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "argv", argv))
            # Chamber records RGB directly. Rebuild episode state but keep Kit alive.
            stack.enter_context(
                patch("mind2act_eval.sim.video.RGBRecorder.prepare", lambda *_: None)
            )
            from isaacsim import SimulationApp

            def launch(config):
                if self.app is not None:
                    return self.app
                # The CLI disables fast shutdown to persist artifacts. Chamber
                # already receives scores before close. Avoid unloading SDG twice.
                return SimulationApp(dict(config, fast_shutdown=True))

            stack.enter_context(patch("isaacsim.SimulationApp", launch))
            self.sim = IsaacSimulator(
                spec.clock,
                output,
                physical_gpu=gpu,
                cameras=spec.config.get("cameras"),
                observe_wrist_cameras=True,
            )
            self.app = self.sim.app
        if receipt is not None:
            verify_native_mdl_search(receipt)
        self.robot = X5Robot(
            rgb_reader=self.sim.rgb,
            usd_path=assets.resolve("x5"),
            rest=spec.config.get("robot_rest"),
            physics_hz=spec.clock.physics_hz,
        )
        self.sim._record_frames = lambda frames: None
        self.sim.open_stage(prepare_open_station(spec, assets, output))
        self.task = load_task(spec.task_id)
        ctx = BuildContext(self.sim, self.robot, assets, output, variation)
        for service in (self.robot, self.sim):
            service.bind_task_instance(spec, output)
        self.scene = self.task.build(spec, ctx)
        self.robot.initialize(ctx.world)
        if variation:
            variation.verify(native=True, stage=self.sim.stage)
        # Attach to Mini World's own products before the tick-zero RGB warmup.
        from isaacsim.sensors.camera import Camera

        initialize = Camera.initialize

        def rgbd(camera, *args, **kwargs):
            result = initialize(camera, *args, **kwargs)
            camera.add_distance_to_image_plane_to_frame()
            return result

        with patch.object(Camera, "initialize", rgbd):
            self.sim.ready()
        if variation:
            variation.verify_visuals(stage=self.sim.stage)
        self.tick = self.steps = 0
        self.evidence = None
        return dict(
            self._observe(),
            info={
                "seed": seed,
                "layout": layout,
                "mode": mode,
                "instance_id": spec.instance_id,
            },
        )

    def _observe(self, render=True):
        from pxr import UsdGeom

        health = self.scene.health()
        if not health.ok:
            raise RuntimeError(health.reason)
        self.sim.prepare_observation(render)
        obs = self.scene.observe(self.tick)
        cache = UsdGeom.XformCache()
        arms = {}
        for side in ("left", "right"):
            path = f"/World/Robot{side.capitalize()}/Asset/link6"
            link = cache.GetLocalToWorldTransform(self.sim.stage.GetPrimAtPath(path))
            q = link.ExtractRotationQuat().GetNormalized()
            arms[side] = {
                "joint_positions": list(getattr(obs, side + "_arm")),
                "gripper_position": float(getattr(obs, side + "_gripper")),
                "ee_pose": [*link.ExtractTranslation(), q.GetReal(), *q.GetImaginary()],
            }
        self.snapshot = None
        if render:
            images, depths, metadata = {}, {}, {}
            for key in ("head", "left_wrist", "right_wrist"):
                name = "cam_" + key
                camera = self.sim._cameras[key]
                images[name] = obs.rgb[key][..., :3].copy()
                h, w = images[name].shape[:2]
                z = np.asarray(camera.get_depth(), dtype=np.float32).reshape(h, w)
                depths[name] = np.where(np.isfinite(z) & (z > 0), z, np.float32(0))
                # Gf matrices act on row vectors. USD camera axes are OpenGL.
                prim = self.sim.stage.GetPrimAtPath(camera.prim_path)
                pose = np.array(cache.GetLocalToWorldTransform(prim)).T
                pose[:3, 1:3] *= -1
                f = w * camera.get_focal_length() / camera.get_horizontal_aperture()
                metadata[name] = {
                    "width": w,
                    "height": h,
                    "intrinsics": [[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]],
                    "extrinsics": pose.tolist(),
                    "convention": "cam_to_world",
                    "axes": "opencv",
                }
            self.snapshot = {
                "images": images,
                "depths": depths,
                "cameras_meta": metadata,
            }
        joints = [*obs.left_arm, obs.left_gripper, *obs.right_arm, obs.right_gripper]
        return dict(
            **(self.snapshot or {}),
            proprio=joints,
            instruction=obs.instruction,
            robot_state={"frame": "world", "arms": arms},
        )

    def render_snapshot(self):
        if self.snapshot is None:
            self._observe()
        return self.snapshot.copy()

    def render(self):
        return self.render_snapshot()["images"]

    def step(self, action, render=True):
        from mind2act_eval.contracts import Action
        from mind2act_eval.runner.completion import completed, completion_kind

        a = np.array(action, dtype=float, copy=True)
        if a.shape != (14,) or not np.isfinite(a).all():
            raise ValueError("Expected 14 finite X5 targets")
        a[[6, 13]] = a[[6, 13]].clip(0, 1)
        target = Action(tuple(a[:6]), tuple(a[7:13]), float(a[6]), float(a[13]))
        scene, task = self.scene, self.spec.task_id
        kind = completion_kind(task)
        done = False
        self.steps += 1
        for _ in range(min(self.spec.clock.ticks_per_action, self.limit - self.tick)):
            self.tick += 1
            if hasattr(scene, "before_step"):
                scene.before_step(self.tick)
            self.robot.apply(target)
            self.sim.step(
                render=render
                and self.tick % (self.spec.clock.physics_hz // self.sim.video_hz) == 0
            )
            if hasattr(scene, "after_step"):
                scene.after_step(self.tick)
            if getattr(scene, "requires_rgb", lambda t: False)(self.tick):
                self.sim.prepare_observation(True)
            self.evidence = scene.evidence(self.tick)
            if kind == "events" and completed(scene, task):
                done = True
                break
        if not done:
            done = bool(getattr(scene, "irreversible_failure", lambda: None)()) or (
                kind == "result" and completed(scene, task)
            )
        timeout = not done and self.tick >= self.limit
        result = self.grade() if done or timeout else {"success": False, "reward": 0.0}
        return (
            self._observe(render),
            result["reward"],
            done,
            timeout,
            {"success": result["success"]},
        )

    def grade(self):
        evidence = (
            self.evidence
            if self.evidence is not None
            else self.scene.evidence(self.tick)
        )
        score = float(self.task.scorer(evidence).value)
        return {"success": score == 100.0, "reward": score / 100.0, "steps": self.steps}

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
                        "description": "Opening (0 closed, 1 open)",
                    },
                ]
            )
        return {
            "dim": 14,
            "low": -np.pi,
            "high": np.pi,
            "fields": fields,
            "control_mode": "joint_abs",
            "description": "Left then right, each arm followed by its gripper",
            "robot_spec": {
                "arms": {
                    side: {
                        "dof": 6,
                        "gripper": {"open": 1, "close": 0},
                        "tcp_frame": "link6",
                        "tcp_offset": [0, 0, 0],
                    }
                    for side in ("left", "right")
                }
            },
            "observation_spec": {
                "cameras": ["cam_head", "cam_left_wrist", "cam_right_wrist"],
                "has_depth": True,
                "proprio_fields": fields,
            },
        }

    def close(self):
        self._release()
        self.work.cleanup()


def make_world(task_name: str, difficulty: str):
    return Mind2ActWorld(task_name, difficulty)
