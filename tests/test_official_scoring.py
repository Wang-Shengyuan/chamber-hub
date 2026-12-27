"""Offline CLI contract, published task inventories, and native evidence."""

import importlib.util
import json
import random
import subprocess
import sys
import time
import tomllib
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
from chamber.cli.checkpoint import Checkpoint
from chamber.rollout.adapters.task import native_world_config
from chamber.scoring import _episode_space_coverage, score_runs
from chamber.spec.dataset import load_dataset
from chamber.spec.resolve import resolve_task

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


@pytest.mark.parametrize(
    "name,main,catalog", [("libero", 40, 130), ("robocasa", 50, 370)]
)
def test_official_episode_scope(name, main, catalog):
    dataset = load_dataset(ROOT / name / "dataset.toml")
    selected = dataset.task_dirs(dataset.official_tasks, tags=dataset.official_tags)
    assert len(selected) == main and len(dataset.all_task_dirs()) == catalog
    ids = [read(path / "task.toml")["task"]["name"] for path in selected]
    plan = [{"task_id": task, "seed": i} for i in range(50) for task in ids]
    partial = _episode_space_coverage(dataset, plan[:main])
    assert partial["planned"] == main and partial["status"] == "partial"
    full = _episode_space_coverage(dataset, plan)
    assert full["planned"] == full["declared"] == main * 50
    assert full["status"] == "full" and not full["incomplete_tasks"]
    assert full["full_catalog"]["declared"] == catalog * 50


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
        sys.modules,
        "robocasa",
        SimpleNamespace(models=SimpleNamespace(), __version__="1.0.1"),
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
    sys.modules["robocasa"].__version__ = "1.0.0"
    with pytest.raises(RuntimeError, match="Expected RoboCasa 1.0.1"):
        adapter.make_world("PrepareCoffee")


def test_robocasa_image_and_horizons():
    folder = ROOT / "robocasa"
    assert read(folder / "dataset.toml")["dataset"]["version"] == "1.0.1"
    docker = (folder / "Dockerfile").read_text()
    assert "8471065f52d088a0070d310c0d6ed599d099089e" in docker
    assert "RUN python /opt/check_prepare_coffee.py" in docker
    for name, limit in [("preparecoffee", 1800), ("adjustwatertemperature", 450)]:
        world = resolve_task(folder / "tasks" / f"robocasa-{name}").meta.world
        assert world.deps.docker_image == "chamber-robocasa:1.0.1"
        assert world.max_steps == limit and world.blind


def test_robotwin_default_preserves_task_settings():
    tasks = load_dataset(ROOT / "robotwin/dataset.toml").task_dirs()
    assert len(tasks) == 50
    space = resolve_task(tasks[0]).meta.episode_space
    assert space.kind == "unbounded" and space.groups["raw_seeds"] == "diagnostic"
    assert space.groups["official_protocol"] == "expert_screened"
    assert space.groups["episodes_per_task"] == 100
    assert space.groups["config_names"] == ["demo_clean", "demo_randomized"]
    for path in tasks:
        world = read(path / "task.toml")["metadata"]["chamber"]["world"]
        task = resolve_task(path)
        config = native_world_config(task)
        kwargs = world["adapter_kwargs"]
        assert kwargs["task_name"] == path.name.removeprefix("robotwin-").replace(
            "-", "_"
        )
        clean = {**kwargs, "config_name": "demo_clean"}
        assert config["adapter_kwargs"] == clean
        assert task.source.data["metadata"]["chamber"]["world"] == {
            **world,
            "adapter_kwargs": clean,
        }
        hard = native_world_config(
            task, adapter_kwargs={"config_name": "demo_randomized"}
        )
        assert hard["adapter_kwargs"] == {**kwargs, "config_name": "demo_randomized"}


@pytest.mark.parametrize("failure", ["error", "missing"])
def test_robotwin_planned_hard_failure_before_reset(tmp_path, failure):
    name = "robotwin/robotwin-beat-block-hammer"
    hard = "demo_randomized"
    plan = [
        {"task_id": name, "seed": i, "metadata": {"config_name": hard}}
        for i in range(2)
    ]
    rows = [episode(name, config_name=hard, reset_info={"config_name": hard})]
    if failure == "error":
        rows.append(episode(name, seed=1, status="error", reset_info=None))
    (tmp_path / "manifest.json").write_text(json.dumps({"episodes": plan}))
    (tmp_path / "episodes.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )
    report = score_runs([tmp_path], dataset=ROOT / "robotwin")["official_score"]
    assert report["by_config"][hard]["success_rate"] == 0.5
    assert report["by_config"]["demo_clean"]["success_rate"] is None
    assert report["by_config"]["demo_clean"]["tasks"] == 0


@pytest.mark.parametrize(
    "planned",
    [
        {"plan": {"config_name": "demo_randomized"}},
        {"metadata": {"config_name": "demo_randomized"}},
        {"plan": {"metadata": {"config_name": "demo_randomized"}}},
        {"plan": {"adapter_kwargs": {"config_name": "demo_randomized"}}},
    ],
)
def test_robotwin_nested_config_and_conflict(monkeypatch, planned):
    score = load(monkeypatch, "metric", "robotwin").score
    success = episode("lift_pot", reset_info={"config_name": "demo_randomized"})
    missing = episode("lift_pot", seed=1, status="missing", **planned)
    groups = score([success, missing])["by_config"]
    assert groups["demo_randomized"]["success_rate"] == 0.5
    assert groups["demo_clean"]["success_rate"] is None
    with pytest.raises(ValueError, match="conflicting config_name"):
        score(
            [episode("lift_pot", reset_info={"config_name": "demo_clean"}, **planned)]
        )


def test_robotwin_rejects_ambiguous_and_conflicting_config(monkeypatch):
    score = load(monkeypatch, "metric", "robotwin").score
    easy = episode("lift_pot", config_name="demo_clean")
    hard = episode("lift_pot", seed=1, config_name="demo_randomized")
    unknown = episode("lift_pot", seed=2, status="error")
    for rows in ([unknown], [hard, unknown], [unknown, easy, hard]):
        with pytest.raises(ValueError, match="missing config_name"):
            score(rows)
    with pytest.raises(ValueError, match="conflicting config_name"):
        score([dict(hard, reset_info={"config_name": "demo_clean"})])


def test_robotwin_raw_seeds_are_not_screened_manifests(monkeypatch):
    score = load(monkeypatch, "metric", "robotwin").score
    rows = [
        episode(
            path.name,
            config_name="demo_clean",
            scene_seed=33,
            native_scores={"scene_plan": {"source": "raw"}},
        )
        for path in (ROOT / "robotwin/tasks").glob("robotwin-*")
    ]
    report = score(rows)
    assert any("raw or unknown" in w for w in report["warnings"])
    assert any("0/50 tasks have 100" in w for w in report["warnings"])
    plan = {"source": "manifest", "sha256": "a" * 64, "count": 100}
    fixed = dict(rows[0], native_scores={"scene_plan": plan})
    by_config = score([fixed])["by_config"]["demo_clean"]
    assert by_config["scene_sources"] == ["manifest"]
    assert by_config["scene_manifests"][fixed["task_id"]]["sha256"] == plan["sha256"]
    other = dict(fixed, native_scores={"scene_plan": dict(plan, sha256="b" * 64)})
    for order in ([fixed, other], [other, fixed]):
        with pytest.raises(ValueError, match="conflicting scene manifest"):
            score(order)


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


def test_robotwin_rejects_adjacent_episode_scene_collision(monkeypatch):
    score = load(monkeypatch, "metric", "robotwin").score
    rows = [
        episode(
            "lift_pot",
            seed=i,
            reset_info={"scene_seed": 5, "config_name": "demo_clean"},
        )
        for i in (4, 5)
    ]
    for order in (rows, rows[::-1]):
        with pytest.raises(ValueError, match="scene_seed 5 reused"):
            score(order)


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
    assert report["by_dimension"]["Generalization"] == {"score": 50, "success_rate": 50}
    assert report["score"] == (50 + 10 + 30 + 40 + 50) / 5
    assert report["success_rate"] == 10 and report["warnings"]
    configs = [
        episode(p.name, raw_score=100)
        for p in (ROOT / "robodojo/tasks").iterdir()
        if p.is_dir()
    ]
    report = run(tmp_path, "robodojo", configs)
    assert len(report["by_task"]) == 42 and report["score"] == 100
    assert len(report["by_dimension"]) == 5
    full = []
    counts = Counter()
    for path in (ROOT / "robodojo/tasks").glob("*/task.toml"):
        count = read(path)["metadata"]["chamber"]["episode_space"]["count"]
        counts[count] += 1
        full.extend(episode(path.parent.name, seed=i) for i in range(count))
    assert counts == {25: 24, 50: 30}
    assert len(full) == 2100
    report = run(
        tmp_path, "robodojo", full + [episode("push_T", False, seed=25, raw_score=0)]
    )
    assert not report["warnings"] and report["score"] == 100


def test_robodojo_make_toast_valid_layout_window(tmp_path):
    # Two rejected bank IDs precede the last official slot. Both variants
    # still contribute 25 trials even if the source reports only 50 points.
    rows = [
        episode(
            name, seed=i, raw_score=50, reset_info={"layout": i + 2, "layout_index": i}
        )
        for name in ("make_toast", "make_toast_random")
        for i in range(25)
    ]
    report = run(tmp_path, "robodojo", rows[::-1])
    assert report["by_task"]["make_toast"] == {"score": 100, "success_rate": 100}
    assert not any(report["layout_diagnostics"]["make_toast"].values())
    rows[-1].update(success=False, reward=0.5)
    report = run(tmp_path, "robodojo", rows)
    assert report["by_task"]["make_toast"] == {"score": 99, "success_rate": 98}


def test_robodojo_checkpoint_after_skipping_unstable_first_layout(tmp_path):
    journal = object.__new__(Checkpoint)
    journal.path = tmp_path / "episodes.jsonl"
    journal.context, journal.attempts = {}, {}
    journal.item = lambda req: {"task_id": req.task_id, "seed": req.seed}
    for suffix in ("", "-random"):
        task_id = "robodojo/robodojo-make-toast" + suffix
        for i in reversed(range(25)):
            info = {"layout": i + 1, "layout_index": i}
            result = SimpleNamespace(success=True, reset_info=info, reward=1.0)
            journal.record(SimpleNamespace(task_id=task_id, seed=i), result, None, 0.1)
    report = score_runs([tmp_path], dataset=ROOT / "robodojo")["official_score"]
    assert report["score"] == report["success_rate"] == 100.0
    assert all(not any(d.values()) for d in report["layout_diagnostics"].values())


def test_robodojo_ambiguous_or_conflicting_layouts(monkeypatch):
    score = load(monkeypatch, "metric", "robodojo").score
    first = episode("build_tower", seed=0, layout=1, layout_index=0)
    for rows, message in [
        ([first, dict(first, layout=2)], "slot 0 assigned to multiple layouts"),
        ([dict(first, reset_info={"layout_index": 1})], "conflicting layout_index"),
        ([dict(first, reset_info={"layout": 2})], "conflicting layout"),
        ([episode("build_tower", seed=0, layout=1)], "missing layout_index"),
        ([dict(first, layout_index=0.5)], "invalid layout_index"),
    ]:
        for order in (rows, rows[::-1]):
            with pytest.raises(ValueError, match=message):
                score(order)


def test_robodojo_rejects_reusing_a_bank_layout(monkeypatch):
    score = load(monkeypatch, "metric", "robodojo").score
    with pytest.raises(ValueError, match="layout 2 assigned to multiple slots"):
        score(
            [
                episode(
                    "build_tower", seed=i, reset_info={"layout": 2, "layout_index": i}
                )
                for i in (0, 1)
            ]
        )


def test_robodojo_layout_order_is_independent_of_shard_order(tmp_path):
    rows = [
        episode(
            "fasten_screws",
            i >= 50,
            seed=i,
            reset_info={"layout": str(i), "layout_index": i},
            raw_score=100 if i >= 50 else 0,
        )
        for i in range(55)
    ]
    shuffled = rows.copy()
    random.Random(123).shuffle(shuffled)
    report = run(tmp_path, "robodojo", rows)
    assert report == run(tmp_path, "robodojo", rows[::-1])
    assert report == run(tmp_path, "robodojo", shuffled)
    assert report["score"] == report["by_task"]["fasten_screws"]["score"] == 0
    assert report["layout_diagnostics"]["fasten_screws"]["excess"] == list(
        range(50, 55)
    )


def test_robodojo_missing_failed_and_duplicate_layouts(tmp_path):
    rows = [
        episode("fasten_screws", requested_seed=50 + i, group_index=1, raw_score=100)
        for i in range(50)
        if i != 2  # Missing even as a placeholder.
    ]
    rows[0].update(status="error")
    rows[1].update(status="error", error="missing episode")
    # Later seeds and siblings must not replace the canonical failed trial.
    rows += [
        episode(
            "fasten_screws",
            layout="0",
            layout_index=0,
            requested_seed=110,
            raw_score=100,
        ),
        episode(
            "fasten_screws",
            reset_info={"layout": "3"},
            requested_seed=53,
            group_index=0,
            status="error",
            raw_score=100,
        ),
        episode(
            "fasten_screws",
            layout=4,
            layout_index=4,
            requested_seed=1,
            status="missing",
            raw_score=100,
        ),
    ]
    report = run(tmp_path, "robodojo", rows)
    assert report == run(tmp_path, "robodojo", rows[::-1])
    assert report["score"] == report["success_rate"] == 90
    diagnostics = report["layout_diagnostics"]["fasten_screws"]
    assert diagnostics["excess"] == []
    assert diagnostics["duplicates"] == [0, 3, 4]
    assert diagnostics["missing"] == [1, 2, 4]


def test_robodojo_prefers_seed_then_group_and_breaks_exact_ties(tmp_path):
    # Runtime layout takes precedence over the seed modulo. Only the first
    # planned sibling counts, regardless of which sibling has the higher score.
    first = episode(
        "build_tower",
        reset_info={"layout": 0, "layout_index": 0},
        requested_seed=7,
        group_index=1,
        raw_score=80,
    )
    second = episode(
        "build_tower", layout=1, layout_index=1, requested_seed=9, raw_score=100
    )
    rows = [
        first,
        dict(first, group_index=2, status="error"),
        dict(first, requested_seed=8, group_index=0, status="error"),
        second,
        dict(second, status="error"),
    ]
    report = run(tmp_path, "robodojo", rows)
    assert report == run(tmp_path, "robodojo", rows[::-1])
    assert report["by_task"]["build_tower"] == {"score": 50, "success_rate": 50}
    assert report["layout_diagnostics"]["build_tower"]["duplicates"] == [0, 1]


def test_robodojo_each_variant_has_its_own_layout_window(tmp_path):
    rows = [
        episode("push_T", seed=i, layout=i, layout_index=i, raw_score=100)
        for i in range(1, 55)
    ]
    rows += [
        episode(
            "push_T_random",
            i >= 25,
            seed=30 + i,
            layout=i,
            layout_index=i,
            raw_score=100 if i >= 25 else 0,
        )
        for i in range(30)
    ]
    report = run(tmp_path, "robodojo", rows[::-1])
    assert report["by_task"]["push_T"] == {"score": 48, "success_rate": 48}
    assert report["layout_diagnostics"]["push_T"]["missing"] == [0]
    assert report["layout_diagnostics"]["push_T_random"]["excess"] == list(
        range(25, 30)
    )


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


def test_geniesim_valid_episode_weighting_and_unrounded_tracks(tmp_path):
    task = "g2crsbwuji_dexmanip_fold_cloth"
    rows = [
        episode(task, native_scores={"DEXHAND2_POLICY_BUDGET_WEIGHTED": 1}),
        episode(task, seed=1, status="error", error="missing episode"),
        episode(task, seed=2, native_scores={"valid": False}),
    ]
    rows.extend(
        episode(
            "g2crsbwuji_dexmanip_stack_bowls",
            False,
            seed=seed,
            native_scores={"POLICY_BUDGET_WEIGHTED": 0},
        )
        for seed in (0, 1)
    )
    rows.append(
        episode(
            "g2crsb90d_wbc_clean_the_blackboard",
            native_scores={"POLICY_BUDGET_WEIGHTED": 1},
        )
    )
    report = run(tmp_path, "geniesim", rows)
    assert report == run(tmp_path, "geniesim", list(reversed(rows)))
    assert report["excluded"] == 2 and report["category"] == "policy"
    season = report["season_ii"]
    track = season["by_track"]["dexmanip"]
    assert track["tasks"] == 2 and track["episodes"] == 3
    assert track["score"] == track["e2e"] == pytest.approx(100 / 3)
    assert season["score"] == pytest.approx(200 / 3)


@pytest.mark.parametrize("value", [None, True, -0.1, 1.01, float("nan")])
def test_geniesim_rejects_invalid_or_missing_budget(monkeypatch, value):
    metric = load(monkeypatch, "metric")
    native = {"WEIGHTED": 1, "STEPS": [{"score": 1}]}
    if value is not None:
        native["POLICY_BUDGET_WEIGHTED"] = value
    with pytest.raises(ValueError, match="POLICY_BUDGET_WEIGHTED"):
        metric.score([episode("g2op_if_pick_block_color", native_scores=native)])


def test_geniesim_unmonitored_task_preserves_diagnostic_summary(tmp_path):
    row = episode(
        "geniesim/g2op_spatial_stack_bowls",
        native_scores={"E2E": 1, "STEPS": [{"name": "stack", "score": 1}]},
    )
    (tmp_path / "episodes.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="POLICY_BUDGET_WEIGHTED"):
        score_runs([tmp_path], dataset=ROOT / "geniesim")
    report = score_runs(
        [tmp_path], dataset=ROOT / "geniesim", allow_metric_rejection=True
    )
    assert report["completed"] == 1 and report["official_score"] is None
    assert "no native PolicyDispatchBudget monitor" in report["official_score_error"]


def test_geniesim_preflight_reports_all_missing_evidence(monkeypatch):
    metric = load(monkeypatch, "metric")
    rows = [
        episode(
            "g2op_spatial_stack_bowls",
            native_scores={"DEXHAND2_POLICY_BUDGET_WEIGHTED": 1},
        ),
        episode(
            "g2crsbwuji_dexmanip_stack_bowls",
            native_scores={"AGENT_BUDGET_WEIGHTED": 1},
        ),
        episode("g1op_s2r_ignored", status="missing"),
    ]
    messages = []
    for order in (rows, rows[::-1]):
        with pytest.raises(ValueError, match="POLICY_BUDGET_WEIGHTED") as exc:
            metric.score(order)
        messages.append(str(exc.value))
    assert messages[0] == messages[1]
    assert (
        "no native PolicyDispatchBudget monitor: g2op_spatial_stack_bowls"
        in messages[0]
    )
    assert (
        "missing native Policy budget evidence: g2crsbwuji_dexmanip_stack_bowls"
        in messages[0]
    )
    assert "ignored" not in messages[0]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_geniesim_nonfinite_progress_cannot_reach_aggregation(monkeypatch, bad):
    score = load(monkeypatch, "metric").score
    native = {"POLICY_BUDGET_WEIGHTED": 1, "STEPS": [{"score": bad}]}
    with pytest.raises(ValueError, match="finite"):
        score([episode("g2crsbwuji_dexmanip_stack_bowls", native_scores=native)])


def test_geniesim_agent_calls_are_distinct_from_policy_dispatches(monkeypatch):
    metric = load(monkeypatch, "metric")
    native = {"POLICY_BUDGET_WEIGHTED": 0.25, "dispatch_count": 2}
    rows = [episode("g2op_if_pick_block_color", native_scores=native)]
    with pytest.raises(ValueError, match="AGENT_BUDGET_WEIGHTED"):
        metric.score(rows, category="agent")
    native["AGENT_BUDGET_WEIGHTED"] = 0.75
    assert metric.score(rows, category="agent")["season_i"]["score"] == 75
    assert metric.score(rows, category="policy")["season_i"]["score"] == 25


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
