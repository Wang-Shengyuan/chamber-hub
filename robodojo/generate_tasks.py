"""Generate the pinned RoboDojo simulation inventory without loading Isaac Sim."""

import json
import os
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# task/RoboDojo/tasks/*.py at 2424484: step_lim and gen_instruction.
# Language-dependent targets are bound by EvalEnv at reset.
TASKS = {
    "align_blocks": (
        200,
        "Use the set square to push the three blocks into a straight, aligned row, then reset the robot arm.",
    ),
    "arrange_largest_number": (
        1050,
        "Arrange the numbers from left to right to form the largest possible number, and place them on the pad.",
    ),
    "arrange_largest_number_random": (
        1050,
        "Arrange the numbers from left to right to form the largest possible number, and place them on the pad.",
    ),
    "build_tower": (1050, "Build a tower using the wooden blocks and wooden boards."),
    "classify_objects": (1100, "Sort the objects by category into the three baskets."),
    "classify_objects_by_language": (
        1100,
        "Sort the objects into the left, middle and right baskets by the categories specified at reset, then return the arms to their starting poses.",
    ),
    "cover_blocks": (
        800,
        "Cover the blocks from left to right, remember their colors, then uncover them in the order: red, green, and blue.",
    ),
    "deposit_coin": (
        300,
        "Pick up the coin from the holder and insert it precisely into the coin bank.",
    ),
    "fasten_screws": (
        1900,
        "Insert and tighten each screw into the nut of the same color.",
    ),
    "fill_egg_holder": (
        700,
        "Place the four eggs from the basket into the egg holder, then close the lid.",
    ),
    "fill_pen_holder": (
        1100,
        "Hold the pen holder with one hand, place all pens into it with the other hand, then put it back down.",
    ),
    "fold_clothes": (500, "Fold the clothes neatly."),
    "fold_clothes_random": (500, "Fold the clothes neatly."),
    "general_pickup": (
        200,
        "Lift the object named in the episode instruction by 10 cm.",
    ),
    "hang_mugs": (800, "Hang all the mugs on the mug rack."),
    "hang_mugs_random": (800, "Hang all the mugs on the mug rack."),
    "imitate_sorting_sequence": (
        1600,
        "Observe the object placement order, remember it, then place the corresponding objects into the basket in the same order.",
    ),
    "insert_key": (
        300,
        "Pick up the key, hand it over to the other hand, insert it into the keyhole, then turn it.",
    ),
    "insert_tubes": (500, "Insert the three tubes into the rack one by one."),
    "make_kong": (
        600,
        "Wait for the opponent to discard a tile, then declare a kong with the matching tiles.",
    ),
    "make_toast": (
        1400,
        "Pick up two slices of bread, place them into the toaster, and press the lever down.",
    ),
    "make_toast_random": (
        1400,
        "Pick up two slices of bread, place them into the toaster, and press the lever down.",
    ),
    "match_and_pick_from_conveyor": (
        700,
        "Remember the first object on the conveyor, then pick the matching object when it appears again.",
    ),
    "organize_table": (
        1000,
        "Place the alarm clock on the drawer, put the figurine on the stand, place the mouse on the mouse pad, and push the keyboard into the frame.",
    ),
    "pack_objects_into_box": (
        1300,
        "Place all the objects into the box with their front sides facing left.",
    ),
    "pack_objects_into_box_random": (
        1300,
        "Place all the objects into the box with their front sides facing left.",
    ),
    "pick_from_conveyor_by_image": (
        700,
        "Lift the basket more than 8 cm, identify the target object on the conveyor according to the image on the board, pick it up, and place it into the basket.",
    ),
    "play_Xylophone": (
        500,
        "Pick up the mallet and strike all xylophone keys from left to right.",
    ),
    "play_stacking_toy": (1200, "Place all stacking toy pieces onto the correct pegs."),
    "play_tic_tac_toe": (
        1100,
        "Play tic-tac-toe as the first player and fill the board with the opponent.",
    ),
    "plug_in_charger": (400, "Plug the charger into the power strip."),
    "pour_balls_into_vase": (600, "Pour all the balls from the cup into the vase."),
    "pour_by_language": (
        800,
        "Pour each bottle into its assigned bowl in the order specified at reset, then return the arms to their starting poses.",
    ),
    "pour_liquid_into_cup": (400, "Pour the liquid from the bottle into the cup."),
    "pour_liquid_into_cup_random": (
        400,
        "Pour the liquid from the bottle into the cup.",
    ),
    "press_by_number": (
        700,
        "Press the two red buttons the required number of times according to the number cards, then press the blue button to confirm.",
    ),
    "push_T": (
        600,
        "Push the T-shaped block to align it precisely with the gray T-shaped pad.",
    ),
    "push_T_random": (
        600,
        "Push the T-shaped block to align it precisely with the gray T-shaped pad.",
    ),
    "put_bottles_into_dustbin": (
        700,
        "Pick up the bottles and throw them into the dustbin, using handover when needed.",
    ),
    "solve_equation": (
        300,
        "Complete the equation by selecting the correct missing number or operator and placing it on the pad, then reset the robot arm.",
    ),
    "sort_nesting_dolls_by_size": (
        1050,
        "Arrange the five nesting dolls in a row from left to right, from smallest to largest.",
    ),
    "sort_nesting_dolls_by_size_random": (
        1050,
        "Arrange the five nesting dolls in a row from left to right, from smallest to largest.",
    ),
    "stack_blocks": (550, "Stack the three blocks with different textures."),
    "stack_blocks_by_language": (
        400,
        "Stack the blocks from bottom to top in the order specified at reset.",
    ),
    "stack_blocks_random": (550, "Stack the three blocks with different textures."),
    "stack_bowls": (800, "Stack the three bowls together."),
    "stack_bowls_random": (800, "Stack the three bowls together."),
    "store_laptop_and_headphones": (
        800,
        "Hang the headphones on the headphone stand, close the laptop, then place it into the vertical laptop stand.",
    ),
    "store_laptop_and_headphones_random": (
        800,
        "Hang the headphones on the headphone stand, close the laptop, then place it into the vertical laptop stand.",
    ),
    "store_tools_in_toolbox": (
        900,
        "Place each tool into its matching position in the toolbox, then reset the robot arm.",
    ),
    "swap_T": (
        400,
        "Pick up the two T-shaped blocks, swap their positions, and place them back with the correct orientations.",
    ),
    "swap_blocks": (
        700,
        "Swap the two blocks using the empty mat, pressing the button after each move.",
    ),
    "sweep_blocks": (
        1000,
        "Pick up the broom, hand it over to the right hand, then use the dustpan to sweep the blocks.",
    ),
    "sweep_blocks_random": (
        1000,
        "Pick up the broom, hand it over to the right hand, then use the dustpan to sweep the objects.",
    ),
}


def episode_count(task):
    return 25 if task.endswith("_random") or task + "_random" in TASKS else 50


def main():
    # Use exactly SeedManager.init_eval's bank for the adapter's eval seed 0.
    bank = Path(os.environ["ROBODOJO_ROOT"]) / "Assets/Eval_Layout/RoboDojo/arx_x5/0"
    counts = Counter(
        m[1] for p in bank.iterdir() if (m := re.fullmatch(r"(.+)_\d+\.json", p.name))
    )
    if short := [task for task in TASKS if counts[task] < episode_count(task)]:
        raise ValueError(f"Insufficient evaluation layouts for {sorted(short)}")
    entries = []
    for task, (limit, instruction) in sorted(TASKS.items()):
        slug = "robodojo-" + task.lower().replace("_", "-")
        folder = ROOT / "tasks" / slug
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "instruction.md").write_text(instruction + "\n", encoding="utf-8")
        (folder / "task.toml").write_text(
            f"""schema_version = "1.1"

[task]
name = "robodojo/{slug}"
description = {json.dumps(instruction)}

[metadata.chamber]
format = "chamber/0.4"
kind = "world"
episode_space = {{ kind = "finite", count = {episode_count(task)} }}
resources = {{ gpus = 1, vram_gb = 12.0 }}

[metadata.chamber.world]
deps = {{ docker_image = "chamber-robodojo:1.0" }}
adapter = "../../adapter.py:make_world"
adapter_kwargs = {{ task_name = "{task}" }}
observe = {{ cameras = ["cam_head", "cam_left_wrist", "cam_right_wrist"] }}
max_steps = {limit}
""",
            encoding="utf-8",
        )
        entries.append({"name": slug, "path": f"robodojo/tasks/{slug}"})
    print(
        json.dumps(
            {
                "name": "robodojo",
                "version": "1.0",
                "path": "robodojo",
                "tasks": entries,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
