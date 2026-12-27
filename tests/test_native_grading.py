"""Check official score scaling without launching Isaac Sim."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "success,score,reward",
    [(False, 0, 0.0), (False, 25, 0.25), (False, 100, 1.0), (True, 75, 1.0)],
)
def test_official_grade(success, score, reward):
    rua = runpy.run_path(str(ROOT / "ruabench/adapter.py"))["RUABenchWorld"]
    dojo = runpy.run_path(str(ROOT / "robodojo/adapter.py"))["RoboDojoWorld"]
    sdk = object.__new__(rua)
    sdk.steps = 1
    sdk.final_info = None
    sdk.env = SimpleNamespace(
        finish=lambda: (
            {},
            [0],
            [True],
            [False],
            {"success": [success], "score": [score]},
        )
    )
    world = object.__new__(dojo)
    world.env = SimpleNamespace(
        reward_manager=SimpleNamespace(
            get_reward=lambda final_check: [float(success)],
            get_score=lambda rewards: [score],
        ),
        get_score=lambda: None,
        success=[True],
        take_action_cnt=[1],
    )
    assert sdk.grade()["score"] == score
    for grade, expected in (
        (sdk.grade(), score),
        (world.grade(), 100 if success else score),
    ):
        assert grade["success"] is success
        assert grade["reward"] == reward
        assert grade["raw_score"] == expected


@pytest.mark.parametrize("process_score", [50, 90])
def test_dojo_make_toast_and_holder_completion(process_score):
    dojo = runpy.run_path(str(ROOT / "robodojo/adapter.py"))["RoboDojoWorld"]
    world = object.__new__(dojo)
    world.env = SimpleNamespace(
        reward_manager=SimpleNamespace(
            get_reward=lambda final_check: [1, 0, 1],
            get_score=lambda rewards: [process_score] * 3,
        ),
        get_score=lambda: None,
        success=[True, True, False],
        take_action_cnt=[10, 20, 30],
    )
    grades = world.verify_batch()
    assert [g["success"] for g in grades] == [True, False, False]
    assert [g["raw_score"] for g in grades] == [100, process_score, process_score]
    assert [g["reward"] for g in grades] == [
        1,
        process_score / 100,
        process_score / 100,
    ]
