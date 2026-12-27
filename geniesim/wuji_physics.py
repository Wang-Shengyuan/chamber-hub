"""Native Wuji solvers and their private evaluation state."""

import importlib
import json
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml


def verdict(success, progress):
    return {
        "success": bool(success),
        "raw_score": float(progress),
        "reward": 1.0 if success else float(progress),
    }


class Cube:
    env = None

    def reset(self, config, index, directory, assets, ros):
        from geniesim_benchmark.backends.mujoco.rubik.config import load_config
        from geniesim_benchmark.backends.mujoco.rubik.isaac_render import (
            export_render_model,
        )
        from geniesim_benchmark.backends.mujoco.rubik.native import NativeEnvironment
        from geniesim_benchmark.backends.mujoco.rubik.scenes import episode_scenes
        from geniesim_benchmark.backends.mujoco.rubik.scoring import RubikScorer

        cfg = load_config(
            config, ["--benchmark.policy=hold", "--benchmark.record=false"]
        )
        b, r = cfg.benchmark, cfg.rubik
        self.instruction = r.prompt
        self.env = env = NativeEnvironment(r)
        env.task_name, env.hdr_seed, env.hdr_episode = b.task_name, b.seed, index
        scenes = episode_scenes(
            env.scene_catalog, b.task_name, b.seed, b.num_instances, b.num_episode
        )
        initial = env.reset("", scenes[index])
        self.checker = RubikScorer(
            r.hold_seconds, r.minimum_support_fingers, r.pickup_clearance
        )
        self.checker.initial_height = env.initial_height
        self.done = self.checker.update(initial)
        self.count = 0
        self.interval = 1 / (r.control_hz * env.model.opt.timestep)
        self.limit = int(np.ceil(r.timeout_seconds / env.model.opt.timestep))
        self.step_out = int(np.floor(r.timeout_seconds * r.control_hz))
        export_render_model(env, directory / "cube")
        self.scene = json.loads((directory / "cube/scene.json").read_text())

    def advance(self, row):
        from geniesim_benchmark.backends.mujoco.rubik.native import TaskFailure

        n = round((self.count + 1) * self.interval) - round(self.count * self.interval)
        self.count += 1
        env = self.env
        try:
            for _ in range(min(env.set_action(row, n), self.limit - env.steps)):
                if self.checker.update(env.tick()) or env.steps >= self.limit:
                    self.done = True
                    break
        except TaskFailure:
            self.done = True

    def score(self):
        from geniesim_benchmark.plugins.output_system.dexhand2 import RUBIK_STAGES

        scores = self.checker.scores()
        return verdict(scores["E2E"], np.mean([scores[k] for k in RUBIK_STAGES]))

    def evaluate(self, dispatches, duration):
        from geniesim_benchmark.plugins.output_system.dexhand2 import (
            RUBIK_STAGES,
            RUBIK_TASK,
            make_evaluation,
        )

        scores = self.checker.scores()
        return make_evaluation(
            RUBIK_TASK,
            self.instruction,
            scores,
            stages=RUBIK_STAGES,
            stage_scores=scores,
            e2e=int(scores["E2E"]),
            count=dispatches,
            step_out=self.step_out,
            steps=self.env.steps,
            duration=duration,
            valid=True,
        )

    def snapshot(self):
        from geniesim_benchmark.backends.mujoco.rubik.cameras import camera_state
        from geniesim_benchmark.backends.mujoco.rubik.robot_render import (
            native_to_usd_joint,
        )

        env = self.env

        def pose(body):
            m = np.eye(4)
            m[:3, :3] = env.data.xmat[body].reshape(3, 3)
            m[:3, 3] = env.data.xpos[body]
            return m

        joints = env.data.qpos[env.action_q]
        angles = {
            name: np.deg2rad(value)
            for name, value in env.initial_joints["init_joint_pos"].items()
        }
        angles.update(
            {
                native_to_usd_joint(name): q
                for name, q in zip(
                    env.action_contract()["joint_names"], joints, strict=True
                )
            }
        )
        cameras = {
            name: {
                **camera_state(env.model, env.data, cam),
                **{k: cam[k] for k in ("width", "height", "intrinsics")},
            }
            for name, cam in env.config.cameras.items()
        }
        return joints, {
            "engine": "mujoco",
            "scene": self.scene,
            "angles": angles,
            "base": pose(env.model.body("base_link").id),
            "ends": [pose(env.model.body(f"arm_{s}_end_link").id) for s in "lr"],
            "cubes": {a["name"]: pose(a["id"]) for a in self.scene["cube_bindings"]},
            "cameras": cameras,
        }

    def close(self):
        if self.env is not None:
            self.env.close()


def describe_robot(ros, robot, directory):
    # Give xacro and the USD importer a private ament index for source packages.
    share = directory / "share"
    markers = share / "ament_index/resource_index/packages"
    markers.mkdir(parents=True)
    for package in ros.glob("genie_sim_*"):
        (share / package.name).symlink_to(package, target_is_directory=True)
        (markers / package.name).touch()
    os.environ["AMENT_PREFIX_PATH"] = f"{directory}:/opt/ros/jazzy"
    if not (ros / "genie_sim_robot_model/package.xml").is_file():
        raise FileNotFoundError("Initialize the pinned genie_sim_robot_model submodule")
    launch = runpy.run_path(str(ros / "genie_sim_bringup/launch/utils.py"))
    source = robot["robot_source"]
    keys = ("robot_model", "body", "arm", "gripper")
    xml = launch["build_robot_description"](
        robot_source=source, resolved={k: source[k] for k in keys}
    )
    if not xml:
        raise RuntimeError("Wuji xacro expansion failed")
    path = directory / "description.urdf"
    path.write_text(xml)
    return path


class Assembled:
    sim = None

    def assemble(self, ros, directory, assets, scene, launcher, engine):
        from genie_sim_engine_core.common.params import (
            load_physics_params,
            parse_init_joint_pos,
        )
        from genie_sim_engine_core.common.session import SimpleLogger
        from genie_sim_engine_core.schema import Manifest, SceneConfig

        ipc = engine == "libuipc"
        self.params = p = yaml.safe_load(Path(launcher).read_text())[
            "genie_sim_engine"
        ]["ros__parameters"]
        self.scene = cfg = yaml.safe_load(scene.read_text())
        urdf = describe_robot(ros, cfg["robot"], directory)
        cfg["assemble"] = {"robot": {"urdf_file": str(urdf)}}
        # Feed committed states directly to the ADER runner instead of archiving every tick.
        if ipc:
            cfg["libuipc"].pop("state_recording")
        else:
            cfg["newton"]["scene_plugin"] = str(
                scene.parent / cfg["newton"]["scene_plugin"]
            )
        # The native frame verifier requires the generated URDF/USD below
        # the manifest root. Compose an episode-local root over read-only inputs.
        for name in ("robot", "background"):
            (directory / name).symlink_to(assets / name, target_is_directory=True)
        effective = directory / "scene.yaml"
        effective.write_text(yaml.safe_dump(cfg, sort_keys=False))
        out = directory / "stage"
        module = "genie_sim_engine_libuipc" if ipc else "genie_sim_engine_isaacsim"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "genie_sim_engine_core.assemble",
                "--scene",
                effective,
                "--base-path",
                directory,
                "--output-dir",
                out,
                "--pipeline-module",
                module + ".assemble",
                "--physics-engine",
                "libuipc" if ipc else "isaac_newton",
            ],
            check=True,
            timeout=600,
            cwd=directory,
            stdout=sys.stderr,
        )
        self.manifest = out / "manifest.json"
        self.m = m = Manifest.read(self.manifest)
        from geniesim_benchmark.libuipc.adapter import policy_frame_bindings

        self.bindings = policy_frame_bindings(self.manifest)
        source = SceneConfig.read(effective).robot.robot_source
        logger = SimpleLogger(engine)
        self.dt = 1 / p["physics_hz"]
        options = {
            "robot_prefix": m.robot_prefix,
            "scene_usda": str(m.scene_usda),
            "robot_usda": str(m.robot_usda),
            "render_layer_usda": str(m.render_layer_usda),
            "robot_from_urdf": m.robot_from_urdf,
            "scene_cfg": cfg,
            "scene_yaml_path": str(effective),
            "simulation_app": None,
            "init_joint_pos": parse_init_joint_pos(
                cfg["robot"]["init_joint_pos"], logger
            ),
            "runtime_usd_dump_path": "",
            "newton_solvers_path": str(out / "newton_solvers.json"),
            "logger": logger,
            "params": load_physics_params(
                str(ros / "genie_sim_engine_core/config/physics_params.yaml"), logger
            ),
            "pin_base_to_world": source.pin_base_to_world,
            "pin_base_mode": source.pin_base_mode,
            "convert_joints_to_fixed": list(source.convert_joints_to_fixed),
        }
        options.update(
            {
                k: v
                for k, v in p.items()
                if k.startswith("physics_solver")
                or k in ("physics_hz", "render_hz", "dds_hz", "render_mode")
            }
        )
        return options

    def close(self):
        if self.sim is not None:
            self.sim.shutdown()


class Cloth(Assembled):
    def reset(self, config, index, directory, assets, ros):
        from genie_sim_engine_libuipc.engine import LibuipcEngine
        from geniesim_benchmark.libuipc import scoring
        from geniesim_benchmark.libuipc.config import load_config, materialize_scene

        cfg = load_config(config)
        settings = cfg["libuipc"]
        self.instruction = settings["instruction"]
        self.fps = settings["fps"]
        self.limit = settings["max_steps"]
        self.frames = scoring.SCORING_FRAME_INTERVAL
        self.task = settings["task"]
        identity = scoring.prepare_assets(cfg, cfg["repo_root"], assets)
        scene = materialize_scene(
            cfg, directory, assets_root=assets, episode_index=index
        )
        options = self.assemble(
            ros, directory, assets, scene, settings["launcher"], "libuipc"
        )
        geometry = scoring.scene_geometry(
            self.scene, assets, stage_path=self.m.scene_usda
        )
        if geometry["meshes"] != identity["meshes"]:
            raise ValueError("Assembled geometry does not match the checker profile")
        self.profile = scoring.load_profile(self.task)
        alias = scoring.TASK_ALIASES[self.task]
        module = importlib.import_module(
            f"geniesim_benchmark.plugins.ader.wuji_{alias}_runner"
        )
        self.checker = getattr(module, f"Wuji{alias.title()}Runner")(self.profile)
        self.sim = LibuipcEngine(**options)
        self.sim._driver.start_cpu_worker()
        self.count = 0
        self.done = False
        self._update()

    def _update(self):
        from geniesim_benchmark.libuipc.scoring import body_state_to_pose

        sim = self.sim
        start, n = sim._scene._ranges[self.profile["mesh"]["path"]]
        points = sim._state_0.particle_q.numpy()[start : start + n].copy()
        labels = list(sim._model.body_label)

        def pose(name):
            return body_state_to_pose(sim._state_0.body_q.numpy()[labels.index(name)])

        extra = []
        if self.task == "cloth_hanger":
            extra.append(pose("hanger"))
        elif self.task == "drawstring_bag":
            extra.append(np.stack([pose(b["name"]) for b in self.profile["bottles"]]))
        self.checker.update(sim._tick, sim._sim_time, points, *extra)
        self.last = sim._tick

    def advance(self, row):
        from geniesim_benchmark.libuipc.adapter import DRIVE_JOINTS

        sim = self.sim
        self.count += 1
        reply = sim._actions.submit(
            {
                "request_id": str(self.count),
                "source_id": sim._source_id,
                "epoch": sim.reset_epoch,
                "names": list(DRIVE_JOINTS),
                "positions": row.tolist(),
                "duration_s": 1 / self.fps,
            }
        )
        for _ in range(reply["ipc_steps"]):
            sim.step(self.dt, time.monotonic())
            if sim._tick % self.frames == 0:
                self._update()
        self.done = self.count >= self.limit or self.checker.result()["success"]

    def score(self):
        if self.done and self.sim._tick != self.last:
            self._update()
        result = self.checker.result()
        return verdict(result["success"], result["score"])

    def evaluate(self, dispatches, duration):
        from geniesim_benchmark.libuipc.reporting import common_result

        if self.sim._tick != self.last:
            self._update()
        result = self.checker.result()
        result["task_tree_finished"] = self.checker.env.execute_action.is_finished()
        execution = {
            "execution_status": "completed",
            "scoring_status": "scored",
            "steps": self.count,
            "wall_seconds": duration,
            "policy_dispatch_count": dispatches,
        }
        return common_result(
            self.task,
            execution,
            result,
            instruction=self.instruction,
            step_out=self.limit,
        )

    def snapshot(self):
        from genie_sim_engine_libuipc.observation_snapshot import capture_state
        from geniesim_benchmark.libuipc.adapter import DRIVE_JOINTS

        snap = capture_state(self.sim, str(self.count))
        return [snap["joints"][k] for k in DRIVE_JOINTS], {
            "engine": "libuipc",
            "scene": str(self.m.scene_usda),
            "robot": str(self.m.robot_visual_usda),
            "material": self.scene["generalization"]["material"],
            "bindings": self.bindings,
            "cameras": self.scene["cameras"],
            "snapshot": snap,
        }


class Wok(Assembled):
    visual = None

    def reset(self, config, index, directory, assets, ros):
        from genie_sim_engine_newton.engine.newton.engine import NewtonHeadlessEngine
        from genie_sim_engine_newton.engine.newton.visualizers.gl_observation import (
            GlObservationConfig,
            body_indices,
        )
        from genie_sim_engine_newton.engine.newton.visualizers.scene_snapshot import (
            SceneSnapshot,
        )
        from genie_sim_engine_newton.engine.newton.wok_evaluation import (
            WokEvaluationSampler,
            WokEvaluator,
        )
        from genie_sim_engine_newton.engine.newton.wok_evaluation_ros import (
            WokEvaluationRosConfig,
        )
        from geniesim_benchmark.newton.instances import prepare_instances

        cfg = yaml.safe_load(config.read_text())
        self.instruction = cfg["instruction"]
        self.limit = cfg["max_steps"]
        plan = prepare_instances(
            config, cfg, directory / "layouts", assets, "127.0.0.1:0"
        )[index]
        options = self.assemble(
            ros, directory, assets, plan.scene, plan.launcher, "newton"
        )
        self.sim = NewtonHeadlessEngine(**options)
        self.sim.startup(headless=True)
        self.sampler = WokEvaluationSampler(self.sim)
        self.checker = WokEvaluator(
            self.sampler.geometry,
            WokEvaluationRosConfig.from_params(self.params).thresholds,
        )
        self.views = GlObservationConfig.from_params(self.params).views
        self.indices = body_indices(self.sim.body_paths, self.views)
        scene, prefixes = SceneSnapshot.authored_visuals_from_config(
            self.scene["newton"]["authored_visuals"], assets_root=assets
        )
        self.visual = SceneSnapshot(
            self.sim,
            required_meshes=json.loads(
                self.params["isaac_render_required_meshes_json"]
            ),
            authored_robot={"asset_path": str(self.m.robot_visual_usda)},
            robot_bodies=self.m.robot["body_paths"],
            authored_scene=scene,
            hide_shape_prefixes=prefixes,
        )
        self.count = 0
        self.done = False
        self.checker.update(self.sampler.sample(), dt=0.0)

    def advance(self, row):
        from geniesim_benchmark.libuipc.adapter import DRIVE_JOINTS

        self.sim.apply_commands(dict(zip(DRIVE_JOINTS, row, strict=True)), {}, {}, 0)
        self.sim.step(self.dt, time.monotonic())
        self.count += 1
        self.checker.update(self.sampler.sample(), dt=self.dt)
        self.done = self.count >= self.limit or self.checker.progress()["failed"]

    def score(self):
        p = self.checker.progress()
        return verdict(
            p["score"] == p["max_score"] and not p["failed"],
            p["score"] / p["max_score"],
        )

    def evaluate(self, dispatches, duration):
        from geniesim_benchmark.plugins.output_system.dexhand2 import (
            WOK_STAGES,
            WOK_TASK,
            make_evaluation,
        )

        p = self.checker.progress()
        return make_evaluation(
            WOK_TASK,
            self.instruction,
            p,
            stages=WOK_STAGES,
            stage_scores={k: int(v) for k, v in p["milestones"].items()},
            e2e=int(self.score()["success"]),
            count=dispatches,
            step_out=self.limit,
            steps=self.count,
            duration=duration,
            valid=True,
        )

    def snapshot(self):
        from genie_sim_engine_newton.engine.newton.visualizers.gl_observation import (
            mounted_camera_pose,
        )
        from geniesim_benchmark.libuipc.adapter import DRIVE_JOINTS

        sim = self.sim
        q = sim._state_0.joint_q.numpy()
        indices = sim._joint_name_to_dof | sim._joint_name_to_q_idx
        joints = [q[indices[k]] for k in DRIVE_JOINTS]
        poses = sim._state_0.body_q.numpy()
        cameras = {}
        for view, i in zip(self.views, self.indices, strict=True):
            eye, target, up = mounted_camera_pose(poses[i], view)
            cameras[view.name] = {
                "eye": eye,
                "forward": target - eye,
                "up": up,
                "width": view.width,
                "height": view.height,
                "intrinsics": view.calibration,
            }
        return joints, {
            "engine": "newton",
            "scene": self.visual.capture(sim._sim_time_acc),
            "cameras": cameras,
            "bindings": self.bindings,
        }

    def close(self):
        try:
            if self.visual is not None:
                self.visual.close()
        finally:
            super().close()
