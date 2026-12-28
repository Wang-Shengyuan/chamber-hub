"""Offline checks for the published Genie Sim suite and Wuji wire contract."""

import json
import os
import random
import runpy
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from chamber.registry import build_registry
from chamber.rollout.action_spec import ActionSpec
from chamber.rollout.adapters import load_adapter
from chamber.rollout.adapters.task import native_world_config
from chamber.rollout.adapters.worker import AdapterHandler
from chamber.scoring import validate_record
from chamber.spec.dataset import load_dataset
from chamber.spec.resolve import resolve_task
from chamber.task_digest import TaskDigests

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "geniesim"
WUJI = {
    "cloth_hanger": ("libuipc", "Cloth", 2400),
    "drawstring_bag": ("libuipc", "Cloth", 2400),
    "fold_cloth": ("libuipc", "Cloth", 2400),
    "wok_flip": ("newton", "Wok", 600),
    "rubik_cube_solve": ("mujoco", "Cube", 1800),
}


def test_geniesim_catalog():
    tasks = load_dataset(SUITE / "dataset.toml").task_dirs()
    assert len(tasks) == 136
    assert sum(p.name.startswith("g1op_s2r_") for p in tasks) == 8
    episodes = 0
    for path in tasks:
        task = resolve_task(path)
        assert task.source.data["task"]["name"] == "geniesim/" + path.name
        assert task.meta.episode_space.kind == "finite"
        episodes += task.meta.episode_space.count
        config = native_world_config(task)
        file, entry = config["adapter"].split(":")
        assert (path / file).resolve() == SUITE / "adapter.py"
        assert entry == "make_world"
        assert config["cameras"] == ["head", "left_hand", "right_hand"]
        assert config["warm_reset"]
        kwargs = {"config_name": path.name}
        suffix = path.name.removeprefix("g2crsbwuji_dexmanip_")
        if suffix in WUJI:
            engine, _, steps = WUJI[suffix]
            kwargs["backend"] = engine
            assert config["max_steps"] == steps
            assert task.meta.episode_space.count == 10
        assert config["adapter_kwargs"] == kwargs
    assert episodes == 6652


def test_hub_registry_is_current():
    assert json.loads((ROOT / "registry.json").read_text()) == build_registry(ROOT)


def test_native_progress_is_locked_by_adapter_and_metric(tmp_path):
    task = Path("tasks/g2op_if_pick_block_color")
    shutil.copytree(SUITE / task, tmp_path / task)
    for name in ("dataset.toml", "adapter.py", "metric.py", "score_fields.py"):
        shutil.copyfile(SUITE / name, tmp_path / name)
    source = resolve_task(tmp_path / task).source
    before = TaskDigests().lock(source)
    with (tmp_path / "score_fields.py").open("a") as helper:
        helper.write("\n# changed native progress contract\n")
    after = TaskDigests().lock(source)
    for key in ("task_digest", "grader_digest", "metric_digest"):
        assert before[key] != after[key], key


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.syspath_prepend(str(SUITE))
    import adapter

    return adapter


def configured_arms(adapter, monkeypatch, tmp_path, model, opened, scale, dof=1):
    cfg = {
        "left_arm_joints": list(range(7)),
        "right_arm_joints": list(range(7)),
        "gripper_joints": list(range(2 * dof)),
        "init_gripper_open": [opened] * (2 * dof),
        "gripper_scale": scale,
        "waist_joints": [],
        "head_joints": [],
    }
    monkeypatch.setitem(
        sys.modules,
        "geniesim_benchmark.utils.name_utils",
        NS(ROBOT_CONFIGS={model: cfg}, robot_type_mapping=lambda name: name),
    )
    tasks = tmp_path / "eval_tasks"
    tasks.mkdir()
    (tasks / "test.json").write_text(
        json.dumps({"robot": {"robot_cfg": model + ".json"}})
    )
    world = object.__new__(adapter.World)
    world.bench = NS(args=NS(task_name="test"))
    world.conf = tmp_path
    world._configure()
    return world.action_space_info()["robot_spec"]["arms"]


@pytest.mark.parametrize(
    "model,offset,opening,scale,codes",
    [
        ("G1_omnipicker", [0, 0, 0.14308], 0.785, -1, (-0.785, 0)),
        ("G2_omnipicker", [0, 0, 0.14845], 0.785, -1, (-0.785, 0)),
        ("G2_crsB_90d", [0, 0, 0.185], 1, 1, (0, -0.9)),
        ("arx", [0.15, 0, 0], 0.044, -3.5 / 0.044, (-3.5, 0)),
        ("agilex", [0, 0, 0.14], 0.04, -3.5 / 0.04, (-3.5, 0)),
    ],
)
def test_tcp_and_gripper_codes(
    adapter, monkeypatch, tmp_path, model, offset, opening, scale, codes
):
    from chamber.rollout.harnesses.tool_motion import hand_targets
    from scipy.spatial.transform import Rotation

    arms = configured_arms(adapter, monkeypatch, tmp_path, model, opening, scale)
    for side, arm in arms.items():
        assert arm["tcp_frame"] == "ee" and arm["tcp_offset"] == offset
        grip = arm["gripper"]
        for fraction, code in enumerate(codes):
            assert hand_targets(grip, {"gripper": fraction}) == pytest.approx(code)
        desc = grip["description"]
        assert f"{codes[0]} open, {codes[1]} closed" in desc
        assert "raw sensor" not in desc
        assert ("scaled" in desc) == (model != "G2_crsB_90d")

        # The center link's axes are side-specific. Check the forward rotation
        # independently, since a wrong fixed rotation can still round-trip.
        axes = {
            ("G1_omnipicker", "right"): [0, 0, 180],
            ("arx", "left"): [90, 0, 90],
            ("arx", "right"): [-90, 0, -90],
            ("agilex", "left"): [0, 0, 180],
        }
        local = Rotation.from_euler(
            "xyz", axes.get((model, side), [0, 0, 0]), degrees=True
        )
        for angles in ([0, 90, 0], [27, -41, 109]):
            wrist = Rotation.from_euler("xyz", angles, degrees=True)
            xyz = np.array([0.7, -0.2, 1.1])
            ee = [*xyz, *np.roll(wrist.as_quat(), 1)]
            center = adapter.grasp_center_pose(arm, ee)
            np.testing.assert_allclose(
                center[:3], xyz + wrist.apply(offset), atol=1e-12, rtol=0
            )
            actual = Rotation.from_quat(np.roll(center[3:], -1))
            assert (actual.inv() * wrist * local).magnitude() < 1e-12
            back = adapter.end_link_pose(arm, center)
            np.testing.assert_allclose(back[:3], xyz, atol=1e-12, rtol=0)
            assert abs(np.dot(back[3:], ee[3:])) == pytest.approx(1.0, abs=1e-12)


def test_wuji_hand_base_is_not_a_grasp_center(adapter, monkeypatch, tmp_path):
    from wuji import action_spec

    isaac = configured_arms(adapter, monkeypatch, tmp_path, "G2_crsB_wuji", 0, 1, 20)
    for arms in (isaac, action_spec()["robot_spec"]["arms"]):
        for arm in arms.values():
            assert "tcp_offset" not in arm and "tcp_quaternion" not in arm
            assert "hand base is 0.0341 m along local +Z" in arm["tcp_description"]
            assert "no fixed grasp center" in arm["tcp_description"]
            assert "thumb, index, middle, ring, pinky" in arm["gripper"]["description"]
            assert arm["gripper"]["close"] == [1.0, 0.0, 1.0, 1.0] * 5


def test_unknown_mount_does_not_advertise_zero_offset(adapter):
    assert "tcp_offset" not in adapter._tcp_spec("unknown", "left")


def test_early_submit_releases_eval_before_warm_reset(monkeypatch, adapter):
    world = object.__new__(adapter.World)
    sdk = "geniesim_benchmark."
    monkeypatch.setitem(
        sys.modules,
        sdk + "benchmark.task_benchmark",
        NS(get_hook_callbacks=lambda _: ([], [], [], [])),
    )
    monkeypatch.setitem(
        sys.modules,
        sdk + "plugins.output_system",
        NS(TaskEvaluation=lambda **kw: NS(start_policy_statistics=lambda env: None)),
    )
    monkeypatch.setitem(
        sys.modules,
        sdk + "utils.generalization_utils",
        NS(apply_hdr_texture_generalization=None),
    )
    trees = []

    class Env:
        active = None
        task = NS()

        def set_current_task(self, index):
            assert self.active is None and not self._placeholders
            self.index = index

        def reset(self):
            self.tree = NS(index=self.index, starts=0, updates=0)
            trees.append(self.tree)
            return self.index, random.random(), np.random.rand()

        def do_eval_action(self):
            # SDK ActionManager ignores re-starts of a busy, same-name slot.
            if self.active is None:
                self.active = self.tree
                self.active.starts += 1

        def finish_on_current_frame(self):
            self.active.updates += 1

        def cancel_action(self, slot):
            assert slot == "eval"
            self.active = None

        def get_camera_gen_config(self):
            return {}

        def set_depth_status(self, value):
            pass

        set_infer_status = set_depth_status

    env = Env()
    world.instance = None
    world.episodes = [(0, 0), (0, 1)]
    world.bench = NS(
        env=env,
        task_config={},
        args=NS(seed=13, task_name="same", sub_task_name="task"),
    )
    world._load = lambda instance: setattr(world, "instance", instance)
    world._run = lambda fn, *args: fn(*args)
    world._observe = lambda raw: {"observation": raw}
    world._score = lambda: world.verdict.update(episode=env.active.index)
    world.spec = {"observation_spec": {}}
    before = random.getstate(), np.random.get_state()
    world.reset(0)
    env._placeholders["old"] = world.camera_cache["old"] = True
    assert world.grade()["episode"] == 0 and env.active is None
    warm = world.reset(3)
    assert warm["info"]["layout_index"] == 1
    assert not world.camera_cache and world.grade()["episode"] == 1
    assert [(t.starts, t.updates) for t in trees] == [(1, 1), (1, 1)]
    world.instance = None
    assert world.reset(1) == warm
    world.reset(0)  # Abandon an active evaluation without grading it.
    assert trees[2].updates == 0 and env.active is trees[3]
    assert random.getstate() == before[0]
    np.testing.assert_equal(np.random.get_state(), before[1])

    def broken():
        random.random()
        np.random.rand()
        raise RuntimeError("reset failed")

    env.reset = broken
    with pytest.raises(RuntimeError, match="reset failed"):
        world.reset(1)
    assert random.getstate() == before[0]
    np.testing.assert_equal(np.random.get_state(), before[1])


def test_kit_startup_failure_restores_rng(monkeypatch, adapter):
    cls = adapter.World
    before = random.getstate(), np.random.get_state()

    def boot(name):
        random.seed(12)
        np.random.seed(42)
        raise RuntimeError("boot failed")

    monkeypatch.setitem(cls.__init__.__wrapped__.__globals__, "_boot", boot)
    with pytest.raises(RuntimeError, match="boot failed"):
        cls("task")
    assert random.getstate() == before[0]
    np.testing.assert_equal(np.random.get_state(), before[1])


@pytest.mark.parametrize("stop,expected", [(True, 1), (False, 13), (None, 13)])
def test_wok_tool_stops_and_freezes_native_success(monkeypatch, stop, expected):
    monkeypatch.syspath_prepend(str(SUITE))
    from wuji import WujiWorld

    world = object.__new__(WujiWorld)
    world.dispatches, world.started = 0, time.monotonic()
    world.tool_positions = [0] * 54
    world._observe = dict
    evaluations = []

    class Wok:
        count, done = 0, False

        def advance(self, row):
            self.count += 1
            self.done = self.count == 13  # wok_below_table

        def score(self):
            return {"success": not self.done, "reward": int(not self.done)}

        def evaluate(self, dispatches, duration):
            evaluations.append(self.count)
            value = int(not self.done)
            return {
                "result": {
                    "scores": {
                        "STEPS": [{"name": "food_toss", "score": value}],
                        "E2E": value,
                        "POLICY_BUDGET_WEIGHTED": value,
                    }
                },
                "valid": True,
            }

    world.sim = Wok()
    world.reset = lambda seed, options: {"proprio": world.tool_positions}
    worker = AdapterHandler(world, max_steps=20)
    options = {"_chamber_agent_session": True}
    if stop is not None:
        options["_chamber_stop_on_success"] = stop
    worker.reset(0, options)
    result = worker.step_chunk(
        [{"_chamber_tool": "wait_steps", "arguments": {"steps": 20}}]
    )
    assert result["applied_steps"] == world.sim.count == expected
    assert world.dispatches == 1 and evaluations == [expected]
    world.sim.done = True
    world.grade()["native_scores"]["STEPS"].clear()
    grade = worker.verify()
    assert grade["success"] is bool(stop)
    assert (
        grade["native_scores"]["E2E"]
        == grade["native_scores"]["STEPS"][0]["score"]
        == int(bool(stop))
    )
    assert evaluations == [expected]


def test_isaac_tool_success_skips_final_checker_update(adapter):
    world = object.__new__(adapter.World)
    world.spec = {"fields": [{"name": "arm", "size": 1}], "robot_spec": {"arms": {}}}
    world.tool_positions = [0]
    world._run = lambda fn, *args: fn(*args)
    world.has_depth, world.finished = True, False
    world._observe = lambda obs: obs
    released = []
    world.bench = NS(
        env=NS(
            policy_dispatch_count=0,
            set_policy_step_info=lambda **kw: None,
            cancel_action=released.append,
            set_depth_status=lambda _: None,
            set_infer_status=lambda _: None,
            get_observation=lambda: {"terminal": True},
        )
    )
    world.verdict = {"success": True, "native_scores": {"E2E": 1}}
    world._step = lambda *args: ({}, 1, False, False, {"success": True})
    (result,) = world.execute_command(
        "wait_steps", {"steps": 20}, 20, stop_on_success=True
    )
    assert result[-1]["applied_steps"] == 1 and result[0]["terminal"]
    assert released == ["eval"] and world.grade()["native_scores"]["E2E"] == 1


def test_native_receipt_is_detached_finite_json(adapter):
    result = {
        "scores": {
            "STEPS": [{"name": "Solve", "score": np.float32(1)}],
            "E2E": np.int64(1),
        },
        "weighted_scoring_metric": "POLICY_BUDGET_WEIGHTED",
        "budget_evidence": {"source": "native_runner", "accepted_batches": np.int64(1)},
        "policy_budget_scoring": {"over_budget": np.bool_(False), "factor": None},
    }
    scores = adapter.native_scores(result, 1, valid=np.bool_(True))
    validate_record(
        {
            "task_id": "rubik",
            "seed": 0,
            "status": "ok",
            "success": True,
            "native_scores": scores,
        }
    )
    assert json.loads(json.dumps(scores, allow_nan=False)) == scores
    assert scores["valid"] is True and scores["STEPS"][0]["name"] == "Solve"
    assert scores["budget_evidence"]["source"] == "native_runner"
    result["scores"]["STEPS"][0]["score"] = 0
    assert scores["STEPS"][0]["score"] == 1
    for bad in (np.inf, -np.inf, np.float32(np.nan)):
        result["budget_evidence"]["accepted_batches"] = bad
        with pytest.raises(ValueError, match="budget_evidence.accepted_batches"):
            adapter.native_scores(result, 1)
    invalid = adapter.native_verdict(
        {"scores": {"STEPS": [], "E2E": None}}, 0, valid=False
    )
    assert invalid["native_scores"]["valid"] is False and invalid["raw_score"] == 0


def test_native_stage_horizons():
    horizon = runpy.run_path(str(SUITE / "generate_tasks.py"))["horizon"]

    def stage(n):
        return {"ActionSetWaitAny": [{"Pick": "obj"}, {"StepOut": n}]}

    sequence = {"ActionList": [stage(900), stage(1200), stage(4800)]}
    assert horizon(sequence) == 6900
    assert horizon({"ActionSetWaitAny": [sequence, {"StepOut": 6000}]}) == 6000
    for name, expected in {
        "g2op_if_pick_block_color": 400,
        "g2op_spatial_stack_bowls": 1500,
        "g2crsbwuji_dexmanip_stack_bowls": 2400,
        "g2crsb90d_wbc_clean_the_blackboard": 6000,
        "g2crsb90d_wbc_transport_cartons_to_table": 15600,
    }.items():
        assert native_world_config(SUITE / "tasks" / name)["max_steps"] == expected


@pytest.mark.parametrize("task", WUJI)
def test_wuji_dispatch(task, monkeypatch, tmp_path):
    # Construct through Chamber's sparse-checkout loader. SDK imports wait for reset.
    monkeypatch.setenv("CHAMBER_ASSET_GENIESIM_SOURCE", str(tmp_path / "source"))
    monkeypatch.setenv("CHAMBER_ASSET_GENIESIM_ASSETS", str(tmp_path / "assets"))
    monkeypatch.delenv("CHAMBER_ASSET_GENIESIM_KIT_CACHE", raising=False)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(os, "environ", os.environ.copy())
    path = SUITE / "tasks" / ("g2crsbwuji_dexmanip_" + task)
    config = native_world_config(path)
    world = load_adapter(
        config["adapter"], task_dir=path, root=SUITE, kwargs=config["adapter_kwargs"]
    )
    try:
        assert world.engine.__name__ == WUJI[task][1]
        assert world.config.stem == path.name
        spec = ActionSpec.from_info(world.action_space_info())
        assert spec.dim == 54
        assert [(f.name, f.size) for f in spec.fields] == [
            ("left_arm", 7),
            ("left_gripper", 20),
            ("right_arm", 7),
            ("right_gripper", 20),
        ]
        for rows in ([], [[0] * 53], [[0] * 54, [np.nan] * 54]):
            with pytest.raises(ValueError, match="54 finite"):
                world.step_chunk(rows)
    finally:
        world.close()


def test_wuji_joint_order_and_camera_basis(monkeypatch):
    monkeypatch.syspath_prepend(str(SUITE))
    from wuji import CHAMBER_ORDER, NATIVE_ORDER
    from wuji_render import _camera_pose

    row = np.arange(54)
    native = row[NATIVE_ORDER]
    np.testing.assert_array_equal(native, np.r_[0:7, 27:34, 7:27, 34:54])
    np.testing.assert_array_equal(native[CHAMBER_ORDER], row)
    pose = _camera_pose({"eye": [1, 2, 3], "forward": [0, 0, 2], "up": [0, -1, 0.1]})
    np.testing.assert_allclose(pose[:3, :3], np.eye(3))
    np.testing.assert_allclose(pose[:3, 3], [1, 2, 3])


def test_wuji_reuses_kit_but_releases_each_episode(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SUITE))
    monkeypatch.setattr(os, "environ", os.environ.copy())
    import wuji

    events = []

    class Kit:
        def __init__(self):
            events.append("start")

        def close(self):
            events.append("stop")

    class Solver:
        def reset(self, config, index, directory, assets, ros):
            self.directory = directory
            events.append(index)

        def close(self):
            assert self.directory.is_dir()
            events.append("solver")

    class Renderer:
        def __init__(self, app):
            assert isinstance(app, Kit)

        def close(self):
            events.append("stage")

    monkeypatch.setattr(wuji, "start_kit", Kit)
    monkeypatch.setattr(wuji, "Renderer", Renderer)
    monkeypatch.setitem(wuji.ENGINES, "libuipc", Solver)
    world = wuji.WujiWorld(
        "g2crsbwuji_dexmanip_fold_cloth", "libuipc", tmp_path, tmp_path
    )
    monkeypatch.setattr(world, "_observe", lambda: {"proprio": [0] * 54})
    worker = AdapterHandler(world, max_steps=2400)
    info = worker.reset(10)["info"]
    assert info["requested_seed"] == 10
    assert type(info["layout_index"]) is int and info["layout_index"] == 0
    first = world.sim.directory
    assert worker.reset(1)["info"]["layout_index"] == 1
    second = world.sim.directory
    assert not first.exists() and second.exists()
    world.close()
    assert not second.exists()
    assert events == ["start", 0, "stage", "solver", 1, "stage", "solver", "stop"]
