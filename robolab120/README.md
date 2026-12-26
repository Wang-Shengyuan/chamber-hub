# RoboLab-120

All 120 tabletop tasks in [NVlabs/RoboLab 0.3.3](https://github.com/NVlabs/RoboLab/tree/364f1b8888b6e15f45a87bc918f815cc5ac845ab)
use the DROID joint-position registration. No benchmark tasks are excluded.
The inventory uses the default instruction and difficulty from
[task_metadata.json](https://github.com/NVlabs/RoboLab/blob/364f1b8888b6e15f45a87bc918f815cc5ac845ab/robolab/tasks/_metadata/task_metadata.json)
and the attribute mapping in upstream `robolab/constants.py`.

- Difficulty counts are 64 simple, 39 moderate and 17 complex.
- Axes overlap. There are 84 visual, 42 relational and 34 procedural tags.
  The source gives BananaOnPlateTask, BowlInBinTask and RubiksCubeTask
  no competency attributes. They retain just their difficulty.
- Each task uses its one authored layout. The seed goes to Isaac Lab on
  reset. Initial-pose noise, lighting variations and alternate prompts are
  disabled. Native durations of 20–300 s give 300–4,500 commands at 15 Hz.

## Local worker

Use Linux with NVIDIA RTX, Vulkan, Git LFS and separate host and simulator
interpreters. The host needs Chamber with the native adapter worker. Install
the upstream `isaac51` extra for Python 3.11, Isaac Sim 5.1 and Isaac Lab
2.3.2.post1. The live checks used Isaac Sim 5.1 and a source installation of
Isaac Lab 2.3.2. RoboLab also supports a default Sim 5.0 / Lab 2.2.0 stack
and an optional Sim 6.0.1 / Lab 3 beta stack. This adapter targets the
Sim 5.1 stack and Lab 2's torch tensors and WXYZ quaternions.

From this directory, choose an external checkout location and an available GPU.
Set the Omniverse EULA variable only after accepting NVIDIA's terms.

```sh
export ROBOLAB_ROOT=/path/to/RoboLab
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/NVlabs/RoboLab "$ROBOLAB_ROOT"
(
  cd "$ROBOLAB_ROOT"
  git checkout 364f1b8888b6e15f45a87bc918f815cc5ac845ab
  git lfs pull
  git lfs fsck
  uv sync --python 3.11 --extra isaac51
)
export WORLD_PYTHON="$ROBOLAB_ROOT/.venv/bin/python"
export OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=4 CHAMBER_GPU_IDS=4
chamber lint tasks/*
printf '%s\n' '{"workers":"1","sandbox":"local","sim_gpus":"4","max_turns":5}' > smoke.json
chamber run -p tasks/robolab120-banana-in-bowl --mode rl -c smoke.json \
  --world-python "$WORLD_PYTHON" -a random -k 2
chamber run -p tasks/robolab120-bowl-stacking-left-on-right --mode eval \
  --env local --gpu-ids 4 --world-python "$WORLD_PYTHON" -a random -k 1
```

Kit uses the Chamber GPU index for Vulkan and the first visible CUDA device
for physics. Set `ROBOLAB_KIT_ARGS` for a different Vulkan index
(`--/renderer/activeGpu=N`), a dedicated writable `--portable-root` or an
offline `--ext-folder`. Allow extra time for initial shader compilation.
The 12 GiB reservation is an estimate for one worker.

## Interface and grading

Each command contains seven absolute Franka Panda joint targets in radians
and one Robotiq 2F-85 closure. Arm bounds come from the live articulation.
Closure above 0.5 closes the fingers. Proprioception follows the same order,
with measured finger travel divided by π/4. The end effector uses RoboLab's
`eef_frame` with a nominal 162.8 mm fingertip offset along local +Z.
Poses use environment-local world coordinates and scalar-first quaternions.

The native left shoulder and wrist cameras produce 1280×720 RGB and
pixel-aligned float32 optical depth in metres. Invalid depth is zero.
Calibration maps OpenCV optical coordinates into the same world frame.
Intermediate commands can skip Kit rendering. A subsequent snapshot renders
the current state without advancing physics and caches both sensors together.

RoboLab's termination manager freezes completed episodes. Its recorded
success flag determines completion. The subtask recorder supplies the
current normalized partial score, the same value used for the official
per-step score. A success pays 1. Object states, predicate details and scores
stay outside agent observations. The worker skips demonstration and video
recording.

Regenerate with `python generate_tasks.py "$ROBOLAB_ROOT"`. It checks the
benchmark source files and prints a registry entry to stdout. For CPU tests
install NumPy, SciPy, pytest and Chamber, then run `pytest tests/`.

## Verification on RTX 5090

Chamber lint found zero issues across 120 definitions. Docker Compose lint
was unavailable on the test host. Kit registered all 120 configurations.
The registry check compared instruction, duration, skill tags, difficulty
and the presence of the subtask recorder. Full physics runs were sampled.

AppleAndYogurtInBowlTask and GreenSpoonsInPotTask each advanced one
command with zero render calls, then refreshed both cameras in a single
render. The wrist transform and depth changed. Upstream USD loading logs
unresolved references for the legacy Franka fixture in `ladle_pot.usda`.
RoboLab deactivates that fixture and spawns the robot's own fixture.
GreenSpoonsInPotTask uses this scene and passed reset, step and snapshot.

With seed 42, BananaInBowlTask and BowlStackingLeftOnRightTask each ran
three Open-RUA joint commands and a three-command chunk through
`WarmWorldBridge`. No commands were rejected. State, RGB, snapshot, step,
chunk and submission replies exposed no grading fields or object poses.
Both submitted trajectories verified at six steps.

For each task, the host sampled both cameras at steps 0, 3 and 6. A separate
test hook derived the tabletop height from the PhysX table root and USD
local bound. The grid used x = 0.425, 0.450, 0.475, 0.500 m and
y = 0.015, 0.045, 0.075 m. Rays crossing other rigid objects' USD bounding
boxes were excluded before comparing the projected pixel's measured depth
with the table. This matters when a bowl rim obscures the table. Maximum
3D error at the nearest pixel center was 1.211 mm on 66 visible samples
for the banana scene and 1.176 mm on 54 for the bowls. This check covers
the sampled tabletop region.

Two five-step random RL episodes on the banana task used one boot, one
reuse and zero restarts. Random Eval ran the bowls task for 300 steps.
Harbor validated all three ATIF-v1.6 trajectories. All three scored zero.
These runs check execution and grading plumbing. They do not demonstrate
successful manipulation.
