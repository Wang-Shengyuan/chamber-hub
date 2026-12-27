"""Offline CLI contract, published task inventories, and native evidence."""

import importlib.util
import json
import subprocess
import sys
import time
import tomllib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return tomllib.loads(path.read_text())


def run(tmp_path, dataset, rows):
    folder = ROOT / dataset
    manifest = read(folder / "dataset.toml")["dataset"]
    assert manifest["metric_script"] == "metric.py"
    src, out = tmp_path / "rows.jsonl", tmp_path / "metric.json"
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    subprocess.run(
        [
            sys.executable,
            "-S",
            str(folder / "metric.py"),
            "-i",
            str(src),
            "-o",
            str(out),
        ],
        check=True,
        cwd=tmp_path,
    )
    return json.loads(out.read_text())


def episode(task, success=True, **values):
    return dict(
        task_id=task,
        success=success,
        reward=float(success),
        **{"status": "ok", "seed": 0, **values},
    )


def test_libero_budget_and_macro(tmp_path):
    counts = Counter()
    for path in (ROOT / "libero/tasks").glob("*/*/task.toml"):
        meta = read(path)["metadata"]["chamber"]
        suite = path.parts[-3]
        assert ("leaderboard_40" in meta["tags"]) == (suite != "90")
        assert (
            meta["world"]["max_steps"]
            == {"spatial": 220, "object": 280, "goal": 300, "10": 520, "90": 400}[suite]
        )
        counts[suite] += 1
    assert counts == {"spatial": 10, "object": 10, "goal": 10, "10": 10, "90": 90}
    rows = [
        episode(f"libero/libero-{name}-0", name in {"goal", "90"}) for name in counts
    ]
    rows += [
        episode("libero/libero-goal-0", seed=1, status="error"),
        episode("libero/libero-10-1", False),
    ]
    report = run(tmp_path, "libero", rows)
    assert report["score"] == 0.125
    assert report["by_suite"]["libero_90"] == 1 and report["warnings"]


def test_robocasa_membership_and_aliases(tmp_path):
    rows, splits = [], Counter()
    for path in (ROOT / "robocasa/tasks").glob("*/task.toml"):
        data = read(path)
        meta = data["metadata"]["chamber"]
        tags = meta.get("tags", [])
        if "leaderboard_50" in tags:
            splits[tags[-1]] += 1
        rows.append(
            episode(data["task"]["name"], "atomic_seen" in tags or "alias_of" in meta)
        )
    assert splits == {"atomic_seen": 18, "composite_seen": 16, "composite_unseen": 16}
    report = run(tmp_path, "robocasa", rows)
    assert report["tasks"] == 365 and report["leaderboard_tasks"] == 50
    assert report["score"] == 18 / 50 and report["by_type"]["atomic"] == 18 / 65
    assert report["by_split"] == {
        "atomic_seen": 1,
        "composite_seen": 0,
        "composite_unseen": 0,
    }
    assert not report["warnings"]
    report = run(
        tmp_path,
        "robocasa",
        [
            episode("OpenDrawer", status="error"),
            episode("ManipulateDrawer"),
            episode("WashLettuce"),
            episode("WaffleReheat"),
        ],
    )
    assert report["score"] == pytest.approx(2 / 3)
    assert report["tasks"] == 3 and report["warnings"]


@pytest.mark.parametrize(
    "options, expected", [({}, "pretrain"), ({"split": "target"}, "target")]
)
def test_robocasa_reset_selects_kitchens(monkeypatch, options, expected):
    adapter = load(monkeypatch, "adapter", "robocasa")
    monkeypatch.delenv("ROBOCASA_ASSET_ROOT", raising=False)
    monkeypatch.setenv("MUJOCO_GL", "egl")
    monkeypatch.setitem(
        sys.modules, "robocasa", SimpleNamespace(models=SimpleNamespace())
    )
    monkeypatch.setitem(sys.modules, "robocasa.models", sys.modules["robocasa"].models)
    monkeypatch.setitem(
        sys.modules,
        "robosuite",
        SimpleNamespace(macros=SimpleNamespace(IMAGE_CONVENTION="opengl")),
    )
    calls = []

    def create_env(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            reset=dict,
            get_ep_meta=lambda: {"lang": "open drawer"},
            layout_id=4,
            style_id=8,
        )

    monkeypatch.setitem(
        sys.modules, "robocasa.utils.env_utils", SimpleNamespace(create_env=create_env)
    )
    world = adapter.make_world("OpenDrawer", **options)
    world._observe = dict
    info = world.reset(7)["info"]
    assert calls[0]["split"] == info["split"] == expected
    assert calls[0]["seed"] == 7
    task = read(ROOT / "robocasa/tasks/robocasa-opendrawer/task.toml")
    assert task["metadata"]["chamber"]["world"]["max_steps"] == 750


def test_robotwin_difficulties_and_collision(tmp_path):
    name = "robotwin/robotwin-beat-block-hammer"
    report = run(
        tmp_path,
        "robotwin",
        [
            episode(name, config_name="demo_clean", scene_seed=1),
            episode(
                name, config_name="demo_clean", scene_seed=1, seed=1, status="error"
            ),
            episode(name, False, config_name="demo_randomized", scene_seed=1, seed=2),
        ],
    )
    assert report["by_config"]["demo_clean"]["success_rate"] == 0.5
    assert report["by_config"]["demo_randomized"]["success_rate"] == 0
    assert sum("Duplicate scene_seed" in w for w in report["warnings"]) == 1


def test_robodojo_pairs_before_dimension_macro(tmp_path):
    rows = [
        episode("robodojo/robodojo-stack-bowls", raw_score=80),
        episode("stack_bowls", raw_score=80, seed=1),
        episode("stack_bowls_random", status="error", raw_score=100),
        episode("fasten_screws", False, raw_score=20),
        episode("build_tower", False, raw_score=0),
        episode("organize_table", False, raw_score=30),
        episode("swap_T", False, raw_score=40),
        episode("general_pickup", False, raw_score=50),
    ]
    report = run(tmp_path, "robodojo", rows)
    assert report["by_dimension"]["Generalization"] == {"score": 40, "success_rate": 50}
    assert report["score"] == (40 + 10 + 30 + 40 + 50) / 5
    assert report["success_rate"] == 10 and report["warnings"]
    configs = [
        episode(p.name, raw_score=100)
        for p in (ROOT / "robodojo/tasks").iterdir()
        if p.is_dir()
    ]
    report = run(tmp_path, "robodojo", configs)
    assert len(report["by_task"]) == 42 and report["score"] == 100
    assert len(report["by_dimension"]) == 5
    full = [
        dict(r, seed=i)
        for r in configs
        for i in range(
            25
            if r["task_id"].endswith("-random")
            or (ROOT / "robodojo/tasks" / (r["task_id"] + "-random")).is_dir()
            else 50
        )
    ]
    assert len(full) == 2100
    report = run(
        tmp_path, "robodojo", full + [episode("push_T", False, seed=25, raw_score=0)]
    )
    assert not report["warnings"] and report["score"] == 100


def test_ruabench_offline_all_configs(tmp_path):
    rows = [
        episode(p.parent.name, raw_score=37.5)
        for p in (ROOT / "ruabench/tasks").glob("*/task.toml")
    ]
    report = run(tmp_path, "ruabench", rows)
    assert report["protocol"] == "offline" and "1,095" in report["warnings"][0]
    assert report["configurations"] == 73 and report["milestone_score"] == 37.5
    assert set(report["by_track"]) == {
        "single_arm_atomic",
        "single_arm_compositional",
        "bimanual_gripper",
        "dual_dexterous",
        "single_dexterous_fr3",
    }
    report = run(
        tmp_path,
        "ruabench",
        [
            episode("C-TR-01", raw_score=100),
            episode("DX-EGG-01", status="error", raw_score=100),
        ],
    )
    assert report["success_rate"] == 0.5 and report["milestone_score"] == 50


def test_geniesim_seasons_and_native_points(tmp_path):
    rows = []
    for path in (ROOT / "geniesim/tasks").glob("*/task.toml"):
        task = path.parent.name
        track = task.split("_")[1]
        native = {
            "POLICY_BUDGET_WEIGHTED": {"robust": 0.8, "dexmanip": 0.4, "s2r": 1}.get(
                track, 0.0
            ),
            "E2E": int(track == "robust"),
            "STEPS": [{"score": 0.6}, {"score": 0.4}],
        }
        rows.append(episode(f"geniesim/{task}", raw_score=1, native_scores=native))
    report = run(tmp_path, "geniesim", rows)
    first, second = report["season_i"], report["season_ii"]
    assert (first["tasks"], second["tasks"], report["g1"]["tasks"]) == (78, 50, 8)
    assert (
        first["score"] == 20 and second["score"] == 10 and report["g1"]["score"] == 100
    )
    assert first["e2e"] == 25 and second["e2e"] == 0
    assert first["ader"] == second["ader"] == 50
    assert not report["warnings"]
    report = run(
        tmp_path,
        "geniesim",
        [
            episode("g2op_if_pick_block_color", raw_score=0.25),
            episode("g2op_if_pick_block_color", seed=1, status="error", raw_score=1),
        ],
    )
    assert report["season_i"]["score"] == 12.5 and "season_ii" not in report
    assert any("POLICY_BUDGET_WEIGHTED" in w for w in report["warnings"])


def load(monkeypatch, name, dataset="geniesim"):
    path = ROOT / dataset / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


def test_both_geniesim_adapters_preserve_native_evidence(monkeypatch):
    adapter = load(monkeypatch, "adapter")
    load(monkeypatch, "wuji_physics")
    load(monkeypatch, "wuji_render")
    wuji = load(monkeypatch, "wuji")
    scores = {
        "POLICY_BUDGET_WEIGHTED": 0.42,
        "POLICY_BUDGET_PROCESS": 0.4,
        "POLICY_BUDGET_COMPLETION_BONUS": 0.02,
        "POLICY_BUDGET_STEPS": [{"factor": 0.7}],
        "E2E": 1,
        "STEPS": [{"score": 0.55}],
    }
    result = {
        "scores": scores,
        "budget_evidence": {"accepted_batches": 9},
        "policy_budget_scoring": {"budget": 10},
    }
    world = adapter.World.__new__(adapter.World)
    world.bench = SimpleNamespace(
        env=SimpleNamespace(task=SimpleNamespace(task_progress=[]))
    )
    world.evaluation = SimpleNamespace(
        result=result,
        policy_dispatch_count=9,
        update_policy_statistics=lambda env: None,
        update_progress=lambda p: None,
        summarize_scores=lambda: None,
    )
    world._score()
    other = wuji.WujiWorld.__new__(wuji.WujiWorld)
    other.started, other.dispatches = time.monotonic(), 9
    other.sim = SimpleNamespace(
        evaluate=lambda count, wall: {"result": result, "policy_dispatch_count": count}
    )
    for verdict in (world.verdict, other.grade()):
        assert (
            verdict["reward"] == 1
            and verdict["success"]
            and verdict["raw_score"] == 0.55
        )
        assert verdict["native_scores"] == {
            **scores,
            "dispatch_count": 9,
            "budget_evidence": {"accepted_batches": 9},
            "policy_budget_scoring": {"budget": 10},
        }
