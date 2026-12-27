"""Exercise the installed simulator's checker during the image build, without EGL."""

from unittest.mock import Mock, patch

from robocasa.environments.kitchen.composite.brewing.prepare_coffee import (
    OU,
    Kitchen,
    PrepareCoffee,
)


def check_order(mug_first):
    env = object.__new__(PrepareCoffee)
    machine = env.coffee_machine = Mock()
    machine.gripper_button_far.return_value = True
    env.mug_under_dispenser_at_start = None
    with (
        patch.object(Kitchen, "update_state"),
        patch.object(OU, "gripper_obj_far", return_value=True),
    ):
        for mug, power in [(mug_first, False), (mug_first, True), (True, True)]:
            machine.get_state.return_value = {"turned_on": power}
            machine.check_receptacle_placement_for_pouring.return_value = mug
            env.update_state()
        assert env._check_success() is mug_first


if __name__ == "__main__":
    check_order(False)
    check_order(True)
