"""Pinned RoboTwin 2.0 tasks and task_config/_eval_step_limit.yml horizons."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = {
    "adjust_bottle": (
        400,
        "Lift the bottle upright and move it farther out on the side where it started. Hold the middle of the bottle about 25 cm from the table centerline and 20 cm above the tabletop.",
    ),
    "beat_block_hammer": (400, "Pick up the hammer and strike the block."),
    "blocks_ranking_rgb": (
        1200,
        "Arrange the blocks in a row from left to right in red, green, blue order.",
    ),
    "blocks_ranking_size": (
        1200,
        "Arrange the blocks at the center of the table from largest on the left to smallest on the right.",
    ),
    "click_alarmclock": (400, "Press the button on top of the alarm clock."),
    "click_bell": (400, "Press the center of the bell."),
    "dump_bin_bigbin": (600, "Pour the balls from the small bin into the large bin."),
    "grab_roller": (400, "Grasp the roller with both arms."),
    "handover_block": (
        800,
        "Pick up the red block with the left arm, pass it to the right arm and place it on the blue pad.",
    ),
    "handover_mic": (600, "Pick up the microphone and pass it to the other arm."),
    "hanging_mug": (
        900,
        "Rotate the mug with the left arm and set it in the middle of the table. Hang it on the rack with the right arm.",
    ),
    "lift_pot": (400, "Lift the pot with both arms."),
    "move_can_pot": (400, "Move the can next to the pot."),
    "move_pillbottle_pad": (400, "Place the pill bottle on the pad."),
    "move_playingcard_away": (400, "Move the playing card outward off the table."),
    "move_stapler_pad": (400, "Move the stapler onto the colored mat."),
    "open_laptop": (700, "Open the laptop."),
    "open_microwave": (1500, "Open the microwave."),
    "pick_diverse_bottles": (400, "Pick up both bottles, one with each arm."),
    "pick_dual_bottles": (
        400,
        "Lift both bottles, one with each arm. Bring them side by side over the front center of the table, about 10 cm toward the robot from the table center. Hold their centers about 12 cm apart and 25 cm above the tabletop, keeping the left bottle on the left and the right bottle on the right.",
    ),
    "place_a2b_left": (
        400,
        "Place the first object named at reset to the left of the second object.",
    ),
    "place_a2b_right": (
        400,
        "Place the first object named at reset to the right of the second object.",
    ),
    "place_bread_basket": (
        700,
        "Put the bread in the basket. If there are two pieces, pick them up simultaneously with both arms.",
    ),
    "place_bread_skillet": (500, "Put the bread in the skillet."),
    "place_burger_fries": (
        500,
        "Use both arms to put the burger and fries on the tray.",
    ),
    "place_can_basket": (
        700,
        "Put the can in the basket with one arm and lift the basket with the other.",
    ),
    "place_cans_plasticbox": (800, "Use both arms to put the cans in the plastic box."),
    "place_container_plate": (400, "Place the container on the plate."),
    "place_dual_shoes": (
        600,
        "Put both shoes in the shoebox with their toes pointing left.",
    ),
    "place_empty_cup": (500, "Place the empty cup on the coaster."),
    "place_fan": (400, "Place the fan on the colored mat facing the robot."),
    "place_mouse_pad": (400, "Move the mouse onto the colored mat."),
    "place_object_basket": (
        700,
        "Put the target object in the basket and move the basket slightly away with the other arm.",
    ),
    "place_object_scale": (400, "Place the object on the scale."),
    "place_object_stand": (400, "Place the object on the stand."),
    "place_phone_stand": (400, "Place the phone on its stand."),
    "place_shoe": (500, "Place the shoe on the mat."),
    "press_stapler": (400, "Press the stapler."),
    "put_bottles_dustbin": (1700, "Put the bottles into the dustbin on the left."),
    "put_object_cabinet": (
        700,
        "Open the cabinet drawer with one arm and put the object inside with the other.",
    ),
    "rotate_qrcode": (
        400,
        "Pick up the QR code board and rotate the code to face you.",
    ),
    "scan_object": (
        500,
        "Hold the scanner in one arm and the object in the other. Scan the object.",
    ),
    "shake_bottle": (700, "Shake the bottle."),
    "shake_bottle_horizontally": (700, "Shake the bottle horizontally."),
    "stack_blocks_three": (
        1200,
        "Stack the blocks at the center of the table with red on the bottom, green in the middle and blue on top.",
    ),
    "stack_blocks_two": (
        800,
        "Stack the green block on the red block at the center of the table.",
    ),
    "stack_bowls_three": (1200, "Stack the three bowls."),
    "stack_bowls_two": (900, "Stack the two bowls."),
    "stamp_seal": (400, "Use the stamp on the colored mat."),
    "turn_switch": (400, "Press the switch."),
}


def main():
    for task, (limit, instruction) in sorted(TASKS.items()):
        name = "robotwin-" + task.replace("_", "-")
        folder = ROOT / "tasks" / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "instruction.md").write_text(instruction + "\n")
        (folder / "task.toml").write_text(f"""schema_version = "1.1"

[task]
name = "robotwin/{name}"
description = {json.dumps(instruction)}

[metadata.chamber]
format = "chamber/0.4"
kind = "world"
resources = {{ gpus = 1, vram_gb = 4.0 }}

[metadata.chamber.world]
deps = {{ docker_image = "chamber-robotwin:2.0" }}
adapter = "../../adapter.py:make_world"
adapter_kwargs = {{ task_name = "{task}" }}
max_steps = {limit}

[metadata.chamber.world.observe]
cameras = ["head_camera", "left_camera", "right_camera", "front_camera"]
image_hw = [240, 320]
""")


if __name__ == "__main__":
    main()
