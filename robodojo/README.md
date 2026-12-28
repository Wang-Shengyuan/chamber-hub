# RoboDojo

All 54 interactive simulation tasks in [RoboDojo 2424484](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/242448432b07447a64766ba329416149f630c900) use one [native adapter](adapter.py).
The inventory pairs tracked task classes with YAML configs and preserves each
class's step limit. It includes 42 base tasks and all 12 randomized variants.
The local `xjb_*` composites are outside the official benchmark. There are no
real-only entries in this registry. The `teleop` config flag selects simulation
settings. No offline demonstrations or policy checkpoints are required.

## Local run

Use a Linux NVIDIA host with Vulkan, Chamber Framework 0.1.0 in the host
environment, and a separate Python 3.11 RoboDojo environment with Isaac Sim
5.1, Isaac Lab 2.3.2, cuRobo and the XPolicyLab client. Initialize upstream
submodules and follow the upstream installation instructions. Set
`ROBODOJO_ROOT` to the source checkout with the official simulator assets
under `Assets/` (asset revision `a61fe1e5e5103e5e7731ab9115ca410ffed0749d`).
Include the support robot motions in `Assets/Traj` for the three interactive
Franka scenes. The evaluated policy always controls the dual ARX X5.

From this directory, after accepting the Isaac Sim EULA, select an idle GPU
and use its Vulkan index for Kit. In a container exposing only one device,
the Vulkan index is normally zero.

```sh
export ROBODOJO_ROOT=/path/to/RoboDojo
export WORLD_PYTHON=/path/to/envs/RoboDojo/bin/python
export OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=6 CHAMBER_GPU_IDS=6
chamber lint tasks/*
printf '%s\n' '{"workers":"1","sandbox":"local","sim_gpus":"6","max_turns":5}' > smoke.json
chamber run -p tasks/robodojo-stack-blocks-by-language --mode rl -c smoke.json \
  --world-python "$WORLD_PYTHON" -a random -k 2
chamber run -p tasks/robodojo-align-blocks --mode eval --env local \
  --world-python "$WORLD_PYTHON" -a random -k 1
```

The five-turn cap is only for the RL smoke test. Keep Kit, CUDA and OptiX
caches writable. Local workers place Kit and `eval_result` in their own
scratch directory.
The worker owns the main thread and one SimulationApp. Closing it invokes
Kit's immediate shutdown after the environment has released its cameras.

### Startup diagnostics

If Chamber reports `no hello`, open the worker log named in that error.
First check that `ROBODOJO_ROOT` points to the checkout containing
`env_cfg/arx_x5.yml`. Both settings below are optional for a complete
installation.

* If Kit cannot resolve `omni.kit.usd`, check the version of
  `isaacsim.asset.importer.urdf` pinned by the Isaac Lab experience. For
  example, an installation with only 2.4.30 cannot satisfy a 2.4.31 pin.
  The worker disables Kit's online registry. Set `ROBODOJO_EXTS` to the
  absolute path of a local extension folder containing the required version.
* If setuptools-scm cannot determine the cuRobo version, install cuRobo from
  a Git checkout with version tags. For a source snapshot without Git metadata,
  set `SETUPTOOLS_SCM_PRETEND_VERSION_FOR_NVIDIA_CUROBO` to the snapshot's
  actual version in the worker environment.

### Worker caches

For a paired startup test, set `isolate_shader_cache = true` in the task's
`adapter_kwargs`. Leave `ROBODOJO_KIT_ARGS` free of portable-root overrides.
Each worker gets private writable Kit, driver, CUDA and OptiX cache directories
until shutdown. To seed them, set `ROBODOJO_SHADER_SEED` to a local snapshot
parent and `ROBODOJO_SHADER_KEY` to a single directory name identifying the
driver, GPU model and Kit build. The worker copies only `cache`, `gl`, `cuda`,
`optix` and `xdg` under that key. Missing snapshots start cold. Use a frozen
snapshot from a matching runtime. Keep recording off for timing runs.
`record_video = true` delegates video capture to EvalEnv.

Compare startup, first reset, peak VRAM and first-frame RGB-D with the same
layouts and actions, first at one worker, then at multiple workers per device
with `chamber serve-rollout --max-parallel-boots-per-gpu 1`. Check the native
reward and final grade for every lane.

Allow extra time on a cold shader cache. On an RTX 5090 the first reset of
`hang_mugs_random` exceeded Chamber 0.1.0's 120 s worker call timeout while
Kit was compiling ray-tracing shaders for the cluttered scene. The worker
startup timeout applies only until the initial handshake. A client using
`SubprocessWorldWorker.call` can give the reset request a longer timeout.
The 12 GiB reservation includes headroom over the measured sample workloads.
It is not a measured upper bound across all layouts.

## Interface and scoring

* The `arx_x5/0` evaluation bank supplies 2,100 official episodes. Each of the
  12 Generalization pairs uses the first 25 valid standard and 25 valid random
  layouts. Each of the other 30 tasks uses the first 50 valid layouts.
  Reset maps the seed modulo this per-config count to `info.layout_index`.
  `info.layout` records the original bank ID, which can be larger after skips.
  Each worker checks the bank in order and caches its valid prefix. A cold
  reset at a high index can therefore require several simulator resets.
  For `make_kong`, the worker also checks the support arm's discard with the
  policy arms idle, then resets before presenting the scene. A later change
  in stability raises an error so the run can be investigated.
* The observation instruction combines the scene-specific goal with RoboDojo's
  public detailed description and scoring rubric, including arm return
  requirements where applicable.
* Actions and proprioception have 14 values, left arm first, then right.
  Each group contains six absolute joint angles in radians and one normalized
  gripper opening (0 closed, 1 open). The gripper channel reports the last
  commanded opening and cannot confirm finger contact. Chamber exposes scalar
  bounds of ±π and RoboDojo clips each gripper to [0, 1].
  Before the first action, an arm with all six joint angles within 1 nanoradian
  of zero reports its exact home pose to suppress PhysX settling noise. This
  leaves physics, grippers, EE poses and post-action joint readings untouched.
* `move_eef` takes a world XYZ/WXYZ pose for link6. Each X5 grasp center lies
  0.145 m along local +X from link6. The adapter solves IK once per requested
  arm and holds an idle arm at its measured joints. An IK failure rejects the
  whole command before physics advances. Otherwise each 25 Hz control tick
  spends one official step, until all requested poses are within 3 mm and
  0.02 rad, three ticks stall, the episode ends, or the smaller of 20 ticks
  and the remaining budget is spent. `wait_steps` holds the current joints.
* `cam_head`, `cam_left_wrist`, and `cam_right_wrist` return upright 640×480
  RGB uint8 images. The observation manager synchronizes all three captures.
  Use `num_envs=1` for interactive snapshots with aligned float32 depth in
  meters. Batched RL workers keep the three tiled RGB cameras and report
  `has_depth=false`. Camera transforms and arm poses use the same world
  coordinates relative to each environment's origin.
* Each step uses `EvalEnv.take_action_batch` and its official end check. Step reward
  is binary. Success always earns 100 raw points and reward 1. An unsuccessful
  episode retains its process points (zero if unavailable) and receives those
  points divided by 100 as reward. The worker substitutes local actions for
  the WebSocket policy client and skips MP4 recording.

## Reference image

Build the upstream image from the pinned source with initialized submodules,
then supply the resolved simulator assets as a named BuildKit context. The
second build embeds these assets for Chamber's Docker worker. Allow enough
space for both the simulator and the assets.

```sh
docker build -t robodojo:2424484 "$ROBODOJO_ROOT"
docker build --build-context assets="$(realpath "$ROBODOJO_ROOT/Assets")" \
  -t chamber-robodojo:1.0 .
```

## Task inventory

Set `ROBODOJO_ROOT` and run `python3 generate_tasks.py` to regenerate tasks from the installed layouts.
It prints the registry entry to stdout and leaves the hub registry untouched.
Directory names use the prefix `robodojo-`, lowercase letters and hyphens
in place of underscores. The identifiers below preserve upstream case.

### Generalization (24)

- `arrange_largest_number`
- `arrange_largest_number_random`
- `fold_clothes`
- `fold_clothes_random`
- `hang_mugs`
- `hang_mugs_random`
- `make_toast`
- `make_toast_random`
- `pack_objects_into_box`
- `pack_objects_into_box_random`
- `pour_liquid_into_cup`
- `pour_liquid_into_cup_random`
- `push_T`
- `push_T_random`
- `sort_nesting_dolls_by_size`
- `sort_nesting_dolls_by_size_random`
- `stack_blocks`
- `stack_blocks_random`
- `stack_bowls`
- `stack_bowls_random`
- `store_laptop_and_headphones`
- `store_laptop_and_headphones_random`
- `sweep_blocks`
- `sweep_blocks_random`

### Memory (6)

- `cover_blocks`
- `match_and_pick_from_conveyor`
- `swap_blocks`
- `swap_T`
- `press_by_number`
- `imitate_sorting_sequence`

### Precision (8)

- `fasten_screws`
- `plug_in_charger`
- `insert_tubes`
- `pour_balls_into_vase`
- `play_Xylophone`
- `deposit_coin`
- `insert_key`
- `build_tower`

### Long horizon (8)

- `fill_pen_holder`
- `classify_objects`
- `put_bottles_into_dustbin`
- `play_tic_tac_toe`
- `fill_egg_holder`
- `organize_table`
- `make_kong`
- `play_stacking_toy`

### Open (8)

- `align_blocks`
- `general_pickup`
- `solve_equation`
- `stack_blocks_by_language`
- `classify_objects_by_language`
- `pick_from_conveyor_by_image`
- `store_tools_in_toolbox`
- `pour_by_language`
