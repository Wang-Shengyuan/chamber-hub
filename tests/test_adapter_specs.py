"""Action contracts tested without starting any simulator."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from chamber.rollout.action_spec import ActionSpec

ROOT = Path(__file__).resolve().parents[1]


def world(suite, name):
    module = runpy.run_path(str(ROOT / suite / "adapter.py"))
    return object.__new__(module[name]), module


def spec_of(adapter):
    spec = ActionSpec.from_info(adapter.action_space_info())
    assert sum(f.size for f in spec.fields) == spec.dim
    assert all(f.unit and f.mode and f.description for f in spec.fields)
    return spec


@pytest.mark.parametrize("name", ["RoboTwin", "RoboDojo", "Mind2Act"])
def test_left_first(name):
    adapter, _ = world(name.lower(), name + "World")
    spec = spec_of(adapter)
    assert [f.name for f in spec.fields] == [
        "left_arm",
        "left_gripper",
        "right_arm",
        "right_gripper",
    ]
    assert spec.low_array() == ([-np.pi] * 6 + [0]) * 2
    assert spec.high_array() == ([np.pi] * 6 + [1]) * 2


@pytest.mark.parametrize(
    "robot,dim",
    [
        ("Dexmate", 23),
        ("Aloha", 17),
        ("franka_mobile", 11),
        ("G1Dex3", 1485),
    ],
)
def test_normalized_embodiments(robot, dim):
    adapter, module = world("robowild", "RoboWildWorld")
    adapter.robot_type = robot
    adapter.dim, adapter.description = module["ACTIONS"][robot]
    spec = spec_of(adapter)
    assert spec.dim == dim
    assert (spec.low, spec.high) == (-1, 1)


def test_right_first_width_and_dexterous_limits():
    adapter, _ = world("ruabench", "RUABenchWorld")
    arm = SimpleNamespace(
        name="arx5", arm_joint_names=range(6), gripper_max_width_m=0.088
    )
    adapter.arms = {"right": arm, "left": arm}
    adapter.dim = 14
    adapter._limits()
    spec = spec_of(adapter)
    assert [f.name for f in spec.fields] == [
        "right_arm",
        "right_gripper",
        "left_arm",
        "left_gripper",
    ]
    assert spec.fields[1].unit == "m" and spec.high_array()[6] == 0.088
    arm.gripper_max_width_m = None
    arm.hand_joint_names = range(22)
    adapter.dim = 56
    limits = {"arm_joint_limits": [(-2, 2)] * 6, "hand_joint_limits": [(0, 1)] * 22}
    adapter._limits({"arms": dict.fromkeys(adapter.arms, limits)})
    spec = spec_of(adapter)
    assert spec.fields[1].unit == "rad" and spec.fields[1].size == 22
    assert spec.high_array() == ([2] * 6 + [1] * 22) * 2


def test_pose_controls():
    adapter, _ = world("libero", "LiberoWorld")
    assert [f.size for f in spec_of(adapter).fields] == [3, 3, 1]
    adapter, _ = world("robocasa", "KitchenWorld")
    adapter.env = None
    assert [f.size for f in spec_of(adapter).fields] == [3, 3, 1, 4, 1]
    adapter.env = SimpleNamespace(action_dim=7, action_spec=(-np.ones(7), np.arange(7)))
    assert spec_of(adapter).high_array() == list(range(7))
