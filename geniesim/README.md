# Genie Sim 4 / RoboColiseum

The [pinned upstream checkout](https://github.com/AgibotTech/genie_sim/tree/ae14ebbae2ddaef81ad304ae8ec702c56c105a95)
contains 161 published task configurations. The catalog includes **136 tasks
and 6,652 episodes**. It covers all 128 RoboColiseum tasks (Season I 78/78,
Season II 50/50) and eight G1 simulation tasks.

The 131 Isaac tasks enumerate numeric layout directories in order, then
the problems in each layout. The other five each select one of ten upstream
instances. Seeds wrap modulo the task's episode count. The 6,652 entries
form the full candidate bank. Applying the pinned YAML defaults for layouts
and episodes samples about **3,917 episodes**. Neither count identifies the
hidden leaderboard manifest. Record the actual episode selection with results.

Run `python generate_tasks.py --check` with the source checkout configured
below to verify counts and horizons. Omit `--check` to regenerate the catalog.
Isaac horizons sum sequential stage limits, respecting enclosing `StepOut`
deadlines and robot-specific scoring trees. Native checkers can end earlier.

| Included family | Tasks |
| --- | ---: |
| Instruction following | 10 |
| Manipulation | 10 |
| Spatial | 8 |
| Dexterous manipulation | 10 |
| Fine manipulation | 8 |
| Whole-body control | 8 |
| Cross-embodiment | 24 |
| Robustness | 50 |
| G1 sim-to-real | 8 |

The image supplies ROS libraries. No ROS daemon or policy server is needed.
The eight G1 sim-to-real tasks run the simulation side only.
The remaining 25 published configurations are unscored Sandbox tasks.
Templates, teleoperation and an underscore-prefixed draft are outside the 161.

## Setup

Use a Linux host with user namespaces, bubblewrap, a compatible NVIDIA
driver, Vulkan and enough free space for both the image and the assets.
The OCI image pinned in [dataset.toml](dataset.toml) uses the Isaac Sim
6.2.0.1 container tag. Its Python package metadata reports 6.2.0.0.
The image expects a mounted workspace. The adapter imports the pinned
source trees directly, so each worker can use a read-only root filesystem
without running editable installs.

From this directory, set `STORE` to a dedicated writable absolute path on
a sufficiently large volume. Use Python 3.12 for the harness.

```sh
export CHAMBER_OCI_CACHE_DIR="$STORE/oci"
export CHAMBER_ASSET_GENIESIM_SOURCE="$STORE/source"
export CHAMBER_ASSET_GENIESIM_ASSETS="$STORE/assets"
git clone https://github.com/AgibotTech/genie_sim.git "$CHAMBER_ASSET_GENIESIM_SOURCE"
git -C "$CHAMBER_ASSET_GENIESIM_SOURCE" checkout --detach ae14ebbae2ddaef81ad304ae8ec702c56c105a95
git -C "$CHAMBER_ASSET_GENIESIM_SOURCE" -c 'url.https://github.com/.insteadOf=git@github.com:' \
  submodule update --init -- source/geniesim_ros/src/ros_ws/src/genie_sim_robot_model
python prepare.py
python prepare.py --verify-only
```

[prepare.py](prepare.py) uses the upstream downloader for 5,843 files from
[GenieSimAssets](https://huggingface.co/datasets/agibot-world/GenieSimAssets/tree/12f41e388a953cc2aeb0fe5b8eb516750c8321d9).
The robot submodule provides the xacro and meshes used to assemble the
libuipc and Newton scenes. The checkout pins it at
`fb6de335f6a293605204a17608cf0b22b1fef6de`. Existing installations need
the submodule command and another run of `prepare.py`.

The upstream index targets an older checkout. Nine of the 131 Isaac configs
(including all eight G1 sim-to-real configs) are absent from that selection.
[supplement.json](supplement.json) pins 148 more files by name, size and SHA-256
from asset revision `34e5a838eaf4a1fa69d947c395bc8f44bc0cda56`, including
the README required by the native Rubik package manifest. All 5,991 files are
verified locally, including files already present. Set `HF_ENDPOINT` to an
accessible Hugging Face mirror if needed. Preserve hard links when copying
the cache. The verified tree uses about 16 GiB on disk.

Set `CHAMBER_ASSET_GENIESIM_KIT_CACHE` optionally to a trusted, compatible
Kit cache directory. Each worker copies it into private scratch. On hosts
that prevent a private procfs mount, isolated eval fails closed unless
`CHAMBER_ALLOW_SHARED_PROC=1` is set. Use this override only on a trusted
pod. Processes with the same host UID may see one another's files and
environment through procfs. The fallback mounts procfs read-only except
for the worker's own task directory, which CUDA uses to name threads.

## Running

For example, save this as `run.yaml` outside the dataset and pass its path
as `$JOB`. Select a GPU assigned to your job. The example uses GPU 6.

```yaml
sandbox: oci
sim_gpus: "6"
workers: "1"
episodes: 2
max_turns: 3
max_tokens: 1200
```

Use the warm pool for two episodes.

```sh
chamber run -c "$JOB" tasks/g2op_if_pick_block_color --mode rl
```

For an Agent2Act evaluation, set `POLICY_URL` to the episode's OpenAI-compatible
base URL ending in `/v1`. The harness provisions the upstream package on
demand. To reuse the checkout above, install its `source/agent2act` package
and NumPy into the harness interpreter and set `CHAMBER_AGENT2ACT_ROOT`
to that package directory.

```sh
chamber run -c "$JOB" tasks/g2op_if_pick_block_color --mode eval -k 1 -a agent2act --model Qwen/Qwen3.5-2B --policy-url "$POLICY_URL"
```

The default recipe is for G2 Omnipicker. A different compatible robot needs
a matching `CHAMBER_AGENT2ACT_RECIPE` with absolute arm joints and one gripper
target per arm. The world itself supports multi-joint hands and whole-body
tasks. Consult the returned action fields for ordering and per-arm widths.
Mobile-base targets are deltas relative to the start of the chunk.

## Wuji physics backends

The following tasks use the prefix `g2crsbwuji_dexmanip_`. The OCI image's
Python 3.12 runs the native solver. Isaac Sim renders frozen snapshots on the
worker's main thread. Each reset reuses Kit and creates a fresh solver, USD
stage and camera render products. The first Newton reset can take several
minutes while Warp compiles the collision kernels.

| Task suffix | Physics and action timing | Native grading |
| --- | --- | --- |
| `cloth_hanger`, `drawstring_bag`, `fold_cloth` | libuipc, two 60 Hz ticks per action, 2,400 actions | ADER on the initial state, every tenth tick and the final state |
| `wok_flip` | Newton MJWarp + XPBD, one 60 Hz tick per action, 600 actions | Stable lift and food toss, with the native drop failure check |
| `rubik_cube_solve` | MuJoCo 3.12, 1 ms ticks, speed-limited 30 Hz waypoints, 60 simulated seconds | Pick up, turn and solve on the ranked two-turn catalog |

Actions and proprioception contain 54 absolute joint angles in radians.
Each side contributes seven arm and twenty hand joints, left side first.
Within a hand the order is thumb, index, middle, ring, pinky, with joints
1–4 per finger. The waist and head stay fixed. The renderer uses the
mounted camera transforms and rectified pinhole intrinsics for RGB and
depth. Head images are 640×400. Wrist images are 960×768 for libuipc
and Newton and 1280×1056 for MuJoCo.

## Observations and grading

Physics pauses between requests. Each
submitted action chunk counts as one policy dispatch for upstream budget
monitors. The public snapshot exposes aligned RGB and axial depth in metres,
OpenCV camera-to-world calibration, joint positions, grippers and world-frame
end-effector poses in XYZ + WXYZ order. Zero depth denotes invalid pixels.
When pixel noise, occlusion or frame drops are enabled, all views are RGB-only
for the episode. Lens masks persist between frames and reset with the episode.
Physical camera repositioning alone retains the measured calibration.

### End link and grasp center

`ee_pose` and `move_eef` use the arm's `end_link`. Each parallel gripper's
`robot_spec.arms[side]` gives the center link's local translation in metres
(`tcp_offset`) and rotation in WXYZ order (`tcp_quaternion`). For a wrist
pose `(p, R)`, the center position is `p + R @ tcp_offset`. To reach a center
position with a chosen wrist orientation, subtract the offset rotated by
that **target** orientation. For full poses, `grasp_center_pose` and
`end_link_pose` in [adapter.py](adapter.py) compose and invert the mounted
transform, including the side-specific center axes.

| Robot | Local center offset | Measured gripper_position, open → closed |
| --- | --- | --- |
| G1 Omnipicker | +Z 143.08 mm | −0.785 → 0 (sign-flipped radians) |
| G2 Omnipicker | +Z 148.45 mm | −0.785 → 0 (sign-flipped radians) |
| G2 crsB 90D | +Z 185 mm | 0 → −0.9 (radians) |
| ARX | +X 150 mm | −3.5 → 0 (scaled travel) |
| AgileX | +Z 140 mm | −3.5 → 0 (scaled travel) |

The G2 Omnipicker adds a 5.37 mm connector to the 143.08 mm tool. The 90D
coin task selects `robot_full_body_collision.usda` via its YAML override.
That asset and `robot_fix.usda` both settle at 185 mm under the fixed joint,
despite the 137.45 mm initial transform in `robot_fix.usda`. The tool's
`gripper` command uses a closed fraction from 0 (open) to 1 (closed).

For Wuji, the hand base is 34.1 mm along local +Z. The contact location
depends on finger posture, so the adapter omits the parallel-gripper offset.
`gripper_position` reports four joint angles in radians per finger, ordered
thumb through pinky. This applies to Isaac and the three Wuji physics backends.

Following [equations 9–10](https://arxiv.org/pdf/2611.27042#page=8),
`metric.py` averages valid episodes within each Policy track, then averages
the unrounded track means equally. Missing, errored and explicitly invalid
records are counted separately. Valid unsuccessful attempts remain in the mean.
Partial coverage is diagnostic. The default Policy score requires native
`POLICY_BUDGET_WEIGHTED` (or its DexHand 2 equivalent), based on accepted
action dispatches. Agent budgets count inference calls. Use `--category agent`
only with externally scored `AGENT_BUDGET_WEIGHTED` records from the Agent
submission protocol. The adapter records Policy evidence only, even when a
language model controls the robot. Neither category substitutes raw progress.
The pinned Season I and G1 problem files lack `PolicyDispatchBudget` monitors.
Their native progress and success remain available, but records without a
budget score cannot be included in an official budget-weighted report.

The verifier uses the native task tree or DexHand 2 evaluation report.
Success follows the official E2E flag. Raw score is mean native step progress
and reward is one on success, otherwise that progress. No object poses or
checker state are supplied to the agent.

The inventory audit checked problem counts against instructions, nonempty
action trees, score layouts, robot profiles and direct scene references for
all 131 Isaac tasks. Live reset, step and grade tests sampled nine tasks across
all eight robot configuration files. They do not certify every USD
composition, seed or successful solve.
In particular, the popcorn scene reached reset, step and grade but emitted
PhysX contact memory warnings. Its contact fidelity remains unverified.

For the five additional tasks, CPU-only OCI checks covered scene assembly,
asset and robot bindings, and MuJoCo stepping and grading on all ten layouts.

All five tasks and the Isaac `stack_bowls` regression passed an end-to-end
OCI smoke test on a single RTX 5090. Each worker reset with seed 0, held the
initial joint targets for two actions, returned a native grade, reset again
with seed 1 and closed. The test checked joint and end-effector state, camera
calibration, nonconstant RGB and finite depth with positive pixels in all
three views. Both RGB and depth changed after the action chunk.

All six two-action trials scored zero. The test covers the worker lifecycle and
observation contract. Successful solves and long trajectories remain untested.
The libuipc solver reached its iteration limit on two drawstring-bag frames
and one fold-cloth frame, so contact accuracy on those frames is uncertain.
With shared procfs, the upstream URDF conversion subprocess can report CUDA
error 304 and still finish the CPU conversion. The RTX renderer and CUDA
solvers run in the worker itself.

From a full Hub checkout, run `python tests/geniesim_oci.py 0` with an idle
GPU index to repeat the six checks.
