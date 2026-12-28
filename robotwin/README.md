# RoboTwin 2.0

50 interactive tasks share one Chamber adapter. The simulator loads RoboTwin scenes and assets directly. Expert rollouts are used only when preparing a screened evaluation plan.

## Run locally

Point `ROBOTWIN_ROOT` (default `/opt/RoboTwin`) at a complete RoboTwin 2.0 checkout with `envs`, `assets` and `task_config`. The world Python must already support RoboTwin, SAPIEN 3.0.0b1, Vulkan and the checkout's planner. Chamber 0.1.0 can run in a separate environment. Run from this directory.

```sh
export ROBOTWIN_ROOT=/opt/RoboTwin
export CHAMBER_WORLD_PYTHON=/opt/robotwin-env/bin/python
export CHAMBER_GPU_IDS=5 CUDA_VISIBLE_DEVICES=5
chamber lint tasks/*
chamber run -p tasks/robotwin-lift-pot --mode eval --env local -k 2 --world-python "$CHAMBER_WORLD_PYTHON"
```

If SAPIEN is installed in a separate runtime bundle, set `ROBOTWIN_RUNTIME`
to its root. Chamber prepends `site/` and the OIDN and SAPIEN library paths
before starting the interpreter.

Select the physical GPU available on your machine. Set both GPU variables before launch. With Chamber 0.1.0 native eval, the scheduler uses `CHAMBER_GPU_IDS` during discovery. For a two-worker warm smoke test, save the following as `smoke.json` and run `chamber run -p tasks/robotwin-lift-pot --mode rl -c smoke.json --world-python "$CHAMBER_WORLD_PYTHON"`.

```json
{"workers":"2","episodes":4,"sandbox":"local","max_turns":2,"sim_gpus":"5"}
```

## Interface

- Default `demo_clean`. Set `config_name = "demo_randomized"` in the adapter kwargs for randomized scenes with background textures and clutter. Evaluation requires the numbered textures in `assets/background_texture/unseen`. An empty directory causes upstream scene setup to fail.
- Use one world per worker process. RoboTwin resolves some paths against the current directory and uses process-wide RNGs. Each reset closes the previous task and creates one new scene. Both A/B tasks name the moving and reference objects in the public reset instruction. Reset info retains the original model IDs.
- Reset uses the episode seed for scene generation unless you supply a separate integer, e.g. `reset(seed=42, options={"scene_seed": 7, "allowed_seed_range": [5, 9]})`. Reset info keeps `seed` and `requested_seed` at 42 and reports the accepted `scene_seed`.
- Set `allowed_seed_range = [lo, hi]` in adapter kwargs to restrict the inclusive unsigned 32-bit seed range. Reset options can only narrow it. Single resets propagate `UnStableError` so they cannot accidentally consume a neighbouring episode's scene.
- Send 14 absolute qpos targets in left then right order. Each arm takes six joint angles in radians and a gripper opening from 0 (closed) to 1 (open). Proprioception keeps the native order of measured arm positions and commanded openings. Each arm in `robot_state` reports both measured finger slide positions in metres as `gripper_position` and the normalized opening command as `gripper_command`.
- Each `move_eef` step returns `info.receipt.planning` with a `requested` flag and planning status per arm. A failed arm holds its drive targets while the other arm and grippers can still move. `wait_steps` keeps the native joint and opening targets.
- For either arm the grasp center lies 0.12 m along the local +X axis from the EE pose reported by observations and targeted by `move_eef`. See `robot_spec.arms` for the offset and frame.
- Observations include 320 × 240 RGB from head, left wrist, right wrist and front cameras. Images use the native top-down row order. Joint and EE actions preserve RoboTwin's native interpolation checks and latched success, including in blind sessions. The official per-task step limit truncates unsuccessful episodes.
- The graders for `open_laptop`, `place_object_scale` and `put_object_cabinet` expect the arm selection or initial height normally recorded by the expert. The adapter computes those fields from the initial scene using the same pose tests before the first action.
- Regenerate with `python generate_tasks.py`. The task name is `robotwin-` plus the official ID with underscores replaced by hyphens. Horizons follow `task_config/_eval_step_limit.yml`.

## Planning unique evaluation scenes

Prepare a separate list for each task and difficulty before sharding. In the
simulator environment, call `world.plan_scene_seeds(start=100000, count=100)`
on a dedicated world for that task and config (upstream seed group 0).
The planner visits candidates once in ascending order, skips unstable scenes
and requires both expert planning and task success. It raises if the allowed
range or attempt budget runs out. Unexpected simulator errors propagate.

Save the returned list as the `scene_seeds` adapter kwarg for all workers and
models evaluating that task and difficulty. Use the same zero-based episode
indices across shards. The adapter rejects duplicates, out-of-range indices
and individual scene overrides. Replaying an index selects the same scene
regardless of worker history. Direct seed resets without a plan skip screening.
For each difficulty the official target is 50 tasks × 100 screened scenes.
The journal records raw seeds as diagnostic and identifies each fixed list
by its length and SHA-256 digest of the compact JSON array. Compare each
digest with the corresponding expert-screened list before reporting results.
Supplying a fixed list alone does not certify expert success.
Scoring rejects completed episodes with different requested seeds that share
the same scene within a task and difficulty.

## Optional worker optimizations

Set these independently in the task's `adapter_kwargs` for paired runs.

- `cameras` selects a nonempty subset of the configured views. Keep the task's
  observation declaration aligned. When the policy needs only RGB, use
  `include_depth = false` to skip Position readback. Native selective capture
  takes precedence. Legacy rigs expose both wrists together, so requesting
  one wrist may still capture both. Only selected images and metadata return.
- `reuse_renderer = true` keeps a default SAPIEN engine and renderer in the
  worker only when the previous scene is demonstrably released. Every reset
  constructs a new task and scene. Failed optimized setup or first capture
  retries the same seed with fresh native setup. Stability retries stay separate.
- `lazy_planner = true` defers qpos planner construction on runtimes offering
  this option or the pinned MPlib setup below. Any planner access needed by
  the native joint trajectory still initializes it.

Run the warm smoke test above with the same action sequence for each setting.
Compare accepted scene seeds, selected models, measured joints, every retained
RGB/depth frame, step counts and grades through early termination and reset.
Track renderer identity and VRAM over repeated resets. Use full observations
for agents that inspect arbitrary cameras or depth.

## Reference container

The tested checkout already uses MPlib for planning and the SAPIEN default raster shader. Its task classes, joint-action handler and success checks are used directly. The Dockerfile targets this MPlib variant. An unmodified upstream checkout that imports cuRobo also needs its own compatible cuRobo installation. Supply the checkout as a named build context. Only code, configuration and assets are copied.

```sh
docker build --build-context robotwin_src="$ROBOTWIN_ROOT" -t chamber-robotwin:2.0 .
```

Use NVIDIA Container Toolkit with graphics support. Chamber mounts its worker package and the dataset at runtime.

## Official task IDs

```text
adjust_bottle
beat_block_hammer
blocks_ranking_rgb
blocks_ranking_size
click_alarmclock
click_bell
dump_bin_bigbin
grab_roller
handover_block
handover_mic
hanging_mug
lift_pot
move_can_pot
move_pillbottle_pad
move_playingcard_away
move_stapler_pad
open_laptop
open_microwave
pick_diverse_bottles
pick_dual_bottles
place_a2b_left
place_a2b_right
place_bread_basket
place_bread_skillet
place_burger_fries
place_can_basket
place_cans_plasticbox
place_container_plate
place_dual_shoes
place_empty_cup
place_fan
place_mouse_pad
place_object_basket
place_object_scale
place_object_stand
place_phone_stand
place_shoe
press_stapler
put_bottles_dustbin
put_object_cabinet
rotate_qrcode
scan_object
shake_bottle
shake_bottle_horizontally
stack_blocks_three
stack_blocks_two
stack_bowls_three
stack_bowls_two
stamp_seal
turn_switch
```
