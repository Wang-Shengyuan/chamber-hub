# RoboWild

All 341 official task/robot pairs across 38 scenes use [one adapter](adapter.py).
The [upstream checkout](https://github.com/xlang-ai/RoboWild/tree/369116eb3d5c2434f3b7bd83507a69b80be58fd7)
contains 239 Dexmate Vega-1 tasks. Each of the 34 IDs in
[cross_embodiment_tasks.csv](https://github.com/xlang-ai/RoboWild/blob/369116eb3d5c2434f3b7bd83507a69b80be58fd7/cross_embodiment_tasks.csv)
also runs with Mobile ALOHA, mobile Franka and Unitree G1 with Dex3 hands.
There are no inventory exclusions. Generation checks the authored profiles
and evaluator files. Coverage counts describe definitions, not live test runs.

## Parallel rollouts

Set `num_envs` to 2–8 for a synchronous batch in one Kit process. Use one
environment for interactive sessions. Independent checkout is unsafe. On
Dexmate 01-01 with two environments (seeds 42 and 43), three control calls
with `active_env_ids=[0]` left the wrapper counters at [3, 0], but lane 1's
episode clock advanced three ticks and its largest joint change was 0.785 rad.
The mask limits evaluation and recording while physics advances globally.
After `reset_lane` returned an empty observation, computing observations with
`update_history=False` yielded three RGB views without stepping. Querying the
omitted lane after a masked step raised a missing-observation error.

The adapter uses `reset_vector`, sends one control per live row, and queries
only rows observed in the last step. Chamber retains completed grades. The
capacity and incremental VRAM values are planning estimates. Only Dexmate
01-01 was measured across all four widths.

## Local run

Use Chamber Framework 0.1.0 on a Linux NVIDIA host with Vulkan. Follow
[the installation guide](https://github.com/xlang-ai/RoboWild/blob/369116eb3d5c2434f3b7bd83507a69b80be58fd7/docs/installation.md)
in a separate Python 3.12 environment. Use Isaac Sim 6.0.1.0 with extension
caches, Isaac Lab 3.0.0-beta2 at `354168560f6fd25a3983126fab05f632d858c5d1`
with the RoboWild patch, PyTorch 2.11.0+cu128, Newton 1.2.1 and editable
RoboWild. The headless worker uses the Kit visualizer. Resolve the full
[asset snapshot](https://huggingface.co/datasets/xlangai/RoboWild/tree/74aa6fa7fc511c3185667d04cca3ca1ab41fc868)
including LFS objects and symlinks. After accepting the Isaac Sim EULA,
select an idle GPU and set Kit's Vulkan index separately if needed.
The adapter accepts `ROBOWILD_ASSET_ROOT` from the benchmark configuration
when the upstream `ASSETS_DIR` variable is unset.

```sh
export ASSETS_DIR=/path/to/robowild_assets ISAACLAB_PATH=/path/to/IsaacLab
export WORLD_PYTHON=/path/to/venv/bin/python
export OMNI_KIT_ACCEPT_EULA=YES ISAACSIM_ACCEPT_EULA=Y
export CUDA_VISIBLE_DEVICES=7 CHAMBER_GPU_IDS=7
export ROBOWILD_KIT_ARGS="--/renderer/activeGpu=7 --portable-root $HOME/.cache/robowild-kit"
chamber lint tasks/*
printf '%s\n' '{"workers":"1","sandbox":"local","sim_gpus":"7","max_turns":5}' > smoke.json
chamber run -p tasks/robowild-dexmate-01-01 --mode rl -c smoke.json \
  --world-python "$WORLD_PYTHON" -a random -k 2
chamber run -p tasks/robowild-dexmate-01-01 --mode eval --env local --gpu-ids 7 \
  --world-python "$WORLD_PYTHON" -a random -k 1
```

The reference image builds from this directory with
`docker build --build-context assets="$ASSETS_DIR" -t chamber-robowild:1.0 .`
Allow time and writable cache space for first-run shader compilation.
The 24 GiB reservation is an estimate, not a measured maximum.

On an RTX 5090, first-run Kit shader compilation took about 283 seconds
to reach app readiness. With shaders cached, the 0.1.0 wheel booted the
Dexmate 01-01 worker in 9.49 s. Its first reset took 27.77 s and the
second took 17.21 s. Two five-step RL episodes used one boot, one reuse
and zero restarts. A separate five-step local Eval episode used a fresh
worker. Harbor validated all three ATIF-v1.6 trajectories. All three
random episodes scored zero. No Viser frontend was needed.
The official loader prepared all 239 evaluators in Kit. Live bridge
checks sampled Dexmate, mobile Franka and G1Dex3 on 01-01 and ALOHA on
02-06. Each produced three RGB views, joint motion and a graded submission.

## Observations, control and grading

The official `IsaacLabEnvWrapper` resets one lane with the episode seed.
Observations contain the task instruction, three native RGB camera feeds
and flattened policy terms except the previous action. The named terms in
`state` include relative joint positions and velocities.

Chamber actions use [-1,1] per component. Each arm takes three Cartesian
deltas scaled by 5 cm, three axis-angle deltas scaled by 0.25 rad and
closure mapped to [0,1] (open to closed). Base commands are absolute
odometry targets with x/y scaled by 10 m and yaw by π rad.

* Dexmate (23) uses left arm, right arm, torso x/z/pitch deltas scaled by
  5 cm, 5 cm and 0.25 rad, base, then three head targets scaled by π rad.
* ALOHA (17) uses front left arm, front right arm and base.
* Mobile Franka (11) uses one arm, lift mapped to [0,0.34] m and base.
* G1Dex3 (1485) uses a mode mapped to the nearest ScaleBFM index 0–7,
  then 15 frames of 14 link poses in RoboWild's `TRACKED_BODY_NAMES` order.
  Each pose is xyz scaled by 10 m in the environment frame and a WXYZ
  quaternion (all zeros select identity). The last 14 values are absolute
  Dex3 finger targets scaled by π rad, left then right in SDK order.

One step executes one native control command. The task's
`robot_api_call_limit` sets the Chamber step budget (100 or 200).
This is a low-level control budget, distinct from high-level Harness API
calls. Step reward and final grade use the official evaluator's binary
success. The wrapper retains terminal results and ends early after ten
consecutive successful steps. A short random rollout checks execution,
not task completion.

Regenerate from the pinned checkout with PyYAML installed.
`python generate_tasks.py /path/to/RoboWild` writes the two files per
task and prints the registry entry to stdout.
