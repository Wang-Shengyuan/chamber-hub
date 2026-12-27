# LIBERO-Plus

The 28 Chamber tasks cover 10,030 official variants. Each task is one suite
(`libero_spatial`, `libero_object`, `libero_goal` or `libero_10`) and one
perturbation tag (`layout`, `camera`, `robot`, `language`, `light`,
`background` or `noise`). Both are available through `--tag`.
The upstream `libero_90` training suite is outside the Plus classification.

## Installation

Use a dedicated Python 3.12 world environment and the
[pinned source](https://github.com/sylvestf/LIBERO-plus/tree/4976dc30028e805ff8094b55501d532c48fec182).
Install EGL, GL, GLFW, GLib, OpenMP and ImageMagick with its MagickWand
development libraries. Download the
[pinned assets.zip](https://huggingface.co/datasets/Sylvest/LIBERO-plus/blob/dd2bd61b7d9a6fef1abc52d606e983b41886a149/assets.zip)
outside the Hub. Its SHA-256 is
`96764a4bfbdaea98d4411598caeab235458318fe0f549611b93d1a323027b3cf`.
No training demonstrations or checkpoints are needed.

```sh
# Run outside the Hub in an empty working directory with assets.zip.
git clone https://github.com/sylvestf/LIBERO-plus.git
git -C LIBERO-plus checkout --detach 4976dc30028e805ff8094b55501d532c48fec182
unzip -q assets.zip -d staging
mv staging/inspire/hdd/project/embodied-multimodality/public/syfei/libero_new/release/dataset/LIBERO-plus-0/assets LIBERO-plus/libero/libero/assets
python3.12 -m venv venv
export WORLD_PYTHON="$PWD/venv/bin/python"
"$WORLD_PYTHON" -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
"$WORLD_PYTHON" -m pip install numpy==1.26.4 mujoco==3.2.6 robosuite==1.4.0 \
  gym==0.25.2 bddl==1.0.1 easydict==1.15 matplotlib==3.10.3 \
  opencv-python==4.11.0.86 cloudpickle PyYAML Wand==0.6.13 scikit-image==0.24.0 \
  tifffile==2024.9.20
site=$("$WORLD_PYTHON" -c 'import site; print(site.getsitepackages()[0])')
printf '%s\n' "$PWD/LIBERO-plus" > "$site/libero_plus.pth"
```

The worker creates a private LIBERO config pointing at this checkout. Keep
vanilla LIBERO in a separate interpreter. The installed classification is
checked against its pinned digest and task order before use.

## Run from the Hub root

```sh
export MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0
chamber lint libero-plus/tasks/*/*
chamber run -p libero-plus/tasks/spatial/libero-plus-spatial-camera \
  --mode eval --env local --gpu-ids 0 --world-python "$WORLD_PYTHON" -a random -k 1
chamber run -p libero-plus/tasks/spatial/libero-plus-spatial-language \
  --mode rl --sandbox local --gpu-ids 0 --workers 1 --world-python "$WORLD_PYTHON" -a random -k 2
```

After registry generation, use `-d libero-plus@1.0 --tag camera` to select
all four viewpoint tasks. To enumerate each group once, start at seed 0
and use its own finite `episode_space.count` as the attempt count. For an
equal-axis score, pool the binary successes across suites within each axis,
divide by that axis's variant count, and average the seven rates. A single
mean across all episodes gives more weight to larger axes.

## Episode contract

Within each suite, rows of `benchmark/task_classification.json` are ordered
by one-based ID and filtered by category. Seed modulo group count selects
a row. Its zero-based benchmark index is ID minus one. The full virtual
BDDL name is passed to the Plus wrapper so it can parse the camera, robot
and noise parameters. The benchmark resolves the initial-state bank,
including the new-object subdirectory. The
[one-trial protocol](https://github.com/sylvestf/LIBERO-plus#-evaluation)
uses state zero, followed here by ten uncounted open-gripper settling steps.
Episodes end after 220 (spatial), 280 (object), 300 (goal) or 520 (10) actions.
A warm worker replaces its scene at reset. Only the private reset info
contains the row, suite, axis and seed. Use the reset observation's
`instruction` for the current BDDL language, including paraphrases.

The two 256×256 cameras return upright RGB, optical Z in metres (float32)
and live OpenCV camera-to-world calibration. Use pixel centres
`(column + 0.5, row + 0.5)`. Plus corrupts only agent-view RGB on noise
episodes. The corresponding depth remains geometric. The official noise
filters run once per observed frame with a deterministic task/step seed.
Skipped frames leave physics and proprioception active. The next render or
snapshot refreshes both cameras together.

The 20 Hz Panda OSC action comprises world-frame translation, axis-angle
rotation and gripper closure. The command range is [-1, 1], with scales
0.05 m and 0.5 rad per component and -1 open / +1 close. The structured
EE pose is xyz plus wxyz. Grading uses only the current `check_success()`
predicate. Chamber's default action budget is 300.

## Reproduce checks

`"$WORLD_PYTHON" libero-plus/generate_tasks.py` verifies each registered
name, underlying BDDL and first initial state and regenerates only the task
folders. The registry is maintained separately. Run `pytest libero-plus/tests`
with Chamber and NumPy available. For the opt-in live probe, expose Chamber's
source directory and the adapter to the world interpreter.

```sh
PYTHONPATH="$PWD/../chamber/src:$PWD/libero-plus" \
  "$WORLD_PYTHON" libero-plus/tests/probe_live.py
```

The probe uses a real loopback WarmWorldBridge and an in-process adapter
handler so the verifier can compare public back-projections to MuJoCo rays.
It checks both cameras on smooth visible surfaces, excluding depth edges
and clipping planes. Each of seven episodes submits three Open-RUA steps
and a two-action chunk, then verifies the official binary grade.
