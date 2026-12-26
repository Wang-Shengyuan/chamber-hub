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
    sdk.info = {"success": [success], "score": [score]}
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
    for grade in (sdk.grade(), world.grade()):
        assert grade["success"] is success
        assert grade["reward"] == reward
        assert grade["raw_score"] == score
