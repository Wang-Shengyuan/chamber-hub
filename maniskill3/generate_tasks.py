"""Pinned interactive tasks and episode horizons from ManiSkill 3.0.1."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASKS = {
    "PickClutterYCB": (
        100,
        "Lift the selected object out of the clutter and hold it at the goal.",
    ),
    "PickCubeWidowXAI": (
        50,
        "Use the WidowX AI arm to lift the cube to the target and hold it there.",
    ),
    "DrawSVG": (500, "Trace the outlined SVG path in red with the drawing tool."),
    "InsertFlower": (300, "Insert the flower stem into the vase."),
    "PickSingleYCB": (50, "Pick up the object and hold it at the target position."),
    "PutCarrotOnPlateInScene": (60, "Put the carrot on the plate."),
    "PutEggplantInBasketScene": (120, "Put the eggplant in the basket."),
    "PutSpoonOnTableClothInScene": (60, "Put the spoon on the tablecloth."),
    "StackGreenCubeOnYellowCubeBakedTexInScene": (
        60,
        "Stack the green cube on the yellow cube.",
    ),
    "DrawTriangle": (300, "Trace the outlined triangle in red with the drawing tool."),
    "FMBAssembly1Easy": (
        500,
        "Place the bridge piece at its target on the red assembly board.",
    ),
    "LiftPegUpright": (50, "Stand the horizontal peg upright on the table."),
    "PegInsertionSide": (
        100,
        "Insert the orange end of the peg into the side opening of the box.",
    ),
    "PickCube": (50, "Pick up the cube and hold it at the target position."),
    "PickCubeSO100": (
        50,
        "Use the SO-100 arm to pick up the cube and hold it at the target.",
    ),
    "PlaceSphere": (50, "Place the sphere in the shallow bin and release it."),
    "PlugCharger": (200, "Align the charger prongs with the socket and plug it in."),
    "PokeCube": (50, "Use the peg to push the red cube to the target."),
    "PullCube": (50, "Pull the cube onto the target region."),
    "PullCubeTool": (
        100,
        "Use the L-shaped tool to pull the distant cube toward the target.",
    ),
    "PushCube": (50, "Push the cube forward onto the target region."),
    "PushT": (100, "Push and rotate the T-shaped block to match the target outline."),
    "RollBall": (80, "Roll the ball to the goal region across the table."),
    "SO100GraspCube": (
        64,
        "Grasp and lift the cube, then return the SO-100 arm to its rest pose while holding it.",
    ),
    "StackCube": (
        50,
        "Stack the red cube on the green cube and release it without tipping it.",
    ),
    "StackPyramid": (
        250,
        "Place red beside green and balance the blue cube on top of both.",
    ),
    "TwoRobotPickCube": (
        100,
        "Coordinate both arms to transfer the red cube from the left arm to the right and hold it at the goal.",
    ),
    "TwoRobotStackCube": (
        100,
        "Use the right arm to place green on the target and the left arm to stack blue on green.",
    ),
    "UnitreeG1PlaceAppleInBowl": (
        100,
        "Use the G1 hands to place the apple in the bowl.",
    ),
    "UnitreeG1TransportBox": (
        100,
        "Use both hands to move the box from its table onto the other table.",
    ),
}
for family, limits, instruction in [
    (
        "RotateValve",
        [80, 150, 150, 150, 300],
        "Turn the valve in the required direction through the target angle.",
    ),
    (
        "RotateSingleObjectInHand",
        [300] * 4,
        "Rotate the object about the requested axis without dropping it.",
    ),
    (
        "TriFingerRotateCube",
        [250] * 5,
        "Use the three fingers to match the cube to the target pose.",
    ),
]:
    for level, limit in enumerate(limits):
        TASKS[f"{family}Level{level}"] = (limit, instruction)


def main():
    entries = []
    for env, (limit, instruction) in sorted(TASKS.items()):
        name = f"maniskill3-{env.lower()}"
        obs_mode = "rgb+segmentation" if env.endswith("Scene") else "state"
        grading = "evaluatable = false\n" if env == "PickClutterYCB" else ""
        folder = ROOT / "tasks" / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "instruction.md").write_text(instruction + "\n")
        (folder / "task.toml").write_text(f"""schema_version = "1.1"

[task]
name = "maniskill3/{name}"
description = {json.dumps(instruction)}

[metadata.chamber]
format = "chamber/0.4"
kind = "world"
{grading}resources = {{ gpus = 1, vram_gb = 2.0 }}

[metadata.chamber.world]
deps = {{ docker_image = "chamber-maniskill3:1.0" }}
adapter = "gymnasium"
env_id = "mani_skill.envs:{env}-v1"
env_kwargs = {{ obs_mode = "{obs_mode}", render_mode = "rgb_array", sim_backend = "cpu" }}
max_steps = {limit}
""")
        entries.append(
            {"name": name, "path": folder.relative_to(ROOT.parent).as_posix()}
        )
    (
        ROOT / "dataset.toml"
    ).write_text(f"""# Asset setup and PickClutterYCB grading caveat: see README.md.
# MS_ASSET_DIR=/dev/shm/chamber/maniskill_assets python -m mani_skill.utils.download_asset ycb -y
[dataset]
name = "maniskill3"
version = "1.0"
description = "Official ManiSkill3 interactive manipulation tasks ({len(entries)})"
kind = "world"
tasks = ["tasks/*"]
""")
    registry = ROOT.parent / "registry.json"
    datasets = [e for e in json.loads(registry.read_text()) if e["path"] != ROOT.name]
    datasets.append(
        {"name": ROOT.name, "version": "1.0", "path": ROOT.name, "tasks": entries}
    )
    registry.write_text(json.dumps(datasets, indent=2) + "\n")


if __name__ == "__main__":
    main()
