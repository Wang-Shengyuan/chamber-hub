# RUABench

[RUABench 0.2.0](https://github.com/RLinf/RUABench/tree/9c16f6705de67b7158529cf4c1173cfdc70cc189)
provides 65 tasks in 73 registered configurations. All 73 are included.
The eight FR3 variants share their source tasks with other robots.
The adapter uses live Isaac simulation and the official manual joint-control API.
Raw joint control needs no policy weights, demonstrations or planner environment.
The default image installs the pinned SDK's cuRobo planner for `-a vlm-tools`.
Use `--build-arg WITH_PLANNER=0` only for joint control. The adapter detects
`$RUABENCH_ROOT/.venv-planner/bin/python`. Set `RUABENCH_PLANNER_PYTHON` for a
different planner interpreter. Tool discovery verifies the cuRobo import before
the first model turn.

### Tool motion

Both `ee_pose` and `move_eef` use the native tool link in world XYZ/WXYZ.
For a desired grasp point, subtract the **target** rotation applied to
`tcp_offset` exactly once to get the commanded link position.

- Panda uses `panda_hand` with local +Z 103.345 mm, the estimated midpoint
  of the inner collision pads (94.565–112.125 mm in the release USD).
- ARX5 uses `link6` with local +X 145 mm. The flip-parcel task's +90° Y
  rotation maps its grasp +Z to link +X. Command the link orientation.
- Sharpa uses the ARX5 wrist (`link6`, palm `left_hand_C_MC` or
  `right_hand_C_MC`) or FR3 palm (`right_hand_C_MC`). Fingertip contact
  depends on the finger joints. Neither Sharpa nor the harvest shears
  inherit a parallel-gripper offset.

A move solves IK once, then tracks the accepted joint targets at 20 Hz until
all requested links are within 3 mm and 0.02 rad, joint error stalls for five
ticks, the episode ends, or 60 ticks or the remaining budget are spent.
`wait_steps` retains the arm and finger targets. Sharpa IK locks measured
fingers for its first tick. A requested hand change starts on the next tick
if budget permits. Step info reports arm errors and hand application separately.

Offline IK is checked before activation. An infeasible request returns
`ik_rejected = true` with zero executed actions and skips the queued hand
command. Online physics may advance while planning. The adapter preserves
the SDK's actual counts and elapsed time on rejection. Unknown elapsed time
is fatal. Terminal observations and scores stay fixed until reset, including
when online physics finished during inference.

## Setup

Use Linux, NVIDIA Vulkan, Python 3.11, Isaac Sim 5.1.0 and Isaac Lab 2.3.2.
Install Chamber Framework 0.1.0 separately on the host. After accepting the
Isaac Sim EULA, run the following from this dataset directory. Select an idle
GPU and use its physical index in both variables. RUABench maps the visible
CUDA ordinal to the RTX index by PCI bus ID.

```sh
export RUABENCH_ROOT=/path/to/RUABench
export RUABENCH_USD_ASSETS=/path/to/assets
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y
export CUDA_VISIBLE_DEVICES=6 CHAMBER_GPU_IDS=6
export CHAMBER_RESET_TIMEOUT_S=900 RUABENCH_COLLECTION_STARTUP_TIMEOUT_S=600
git clone https://github.com/RLinf/RUABench "$RUABENCH_ROOT"
(
  cd "$RUABENCH_ROOT"
  git checkout 9c16f6705de67b7158529cf4c1173cfdc70cc189
  bash scripts/install.sh isaac
  bash scripts/install.sh planner  # required for vlm-tools move_eef
  bash scripts/download_assets.sh --dir "$RUABENCH_USD_ASSETS"
)
export WORLD_PYTHON="$RUABENCH_ROOT/.venv-isaac/bin/python"
chamber lint tasks/*
printf '%s\n' '{"workers":"1","sandbox":"local","sim_gpus":"6","max_turns":5}' > smoke.json
chamber run -p tasks/ruabench-pick-parcel-single --mode rl -c smoke.json \
  --world-python "$WORLD_PYTHON" -a random -k 2
chamber run -p tasks/ruabench-pick-parcel-single --mode eval --env local \
  --gpu-ids 6 -c smoke.json --world-python "$WORLD_PYTHON" -a random -k 1
```

The five-turn limit is for smoke testing. The first reset starts both Kit
processes and may compile shaders for several minutes. A cold start of task
46 exceeded 360 seconds on an RTX 5090. The two timeout settings cover the
whole reset and the first camera frame, respectively. The dataset sets
`episode_timeout_s = 1800` for slow scenes and multi-turn rollouts.
Local workers isolate Kit, compiler, texture and buffer files under
`CHAMBER_WORKER_SCRATCH`.
An optional `RUABENCH_OVERLAY` defaults to the checkout's sibling `overlay/`.
The 16 GiB request is a scheduling estimate. For a container build, use
`docker build --build-context assets="$RUABENCH_USD_ASSETS" -t chamber-ruabench:0.2.0 .`.
The [asset revision](https://huggingface.co/datasets/RLinf/RUABench/tree/f4e09489ec7f995d6ed0eed497cd2369a61e51de/asset)
used here contains 9,342 files. Respect the bundled third-party asset licenses.

### Pre-warm the Kit cache

Use a separate snapshot for each GPU model, driver, Kit build and asset
revision. From this dataset directory, with the setup above, run one isolated
reset on an idle GPU. Use a writable cache path without whitespace and the
same physical GPU index as in the setup. Keep the directory after shutdown.

```sh
export CHAMBER_GPU_INDEX="$CUDA_VISIBLE_DEVICES"
seed_parent="${XDG_CACHE_HOME:-$HOME/.cache}/chamber/ruabench"
mkdir -p "$seed_parent"
seed=$(mktemp -d "$seed_parent/kit.XXXXXXXX")
RUABENCH_KIT_CACHE="$seed" "$WORLD_PYTHON" -c '
from adapter import make_world
world = make_world("C-TR-01")
try:
    world.reset(0)
finally:
    world.close()
'
```

After a successful reset and clean shutdown, freeze the snapshot. To reuse
an existing complete snapshot, set `seed` to its absolute path instead.

```sh
test -d "$seed/physics" && test -d "$seed/renderer" || exit 1
chmod -R a-w "$seed"
unset RUABENCH_KIT_CACHE
export RUABENCH_SEED_CACHE_ROOT="$seed"
printf 'Kit seed: %s\n' "$RUABENCH_SEED_CACHE_ROOT"
```

Keep that path on persistent storage. For faster local reads, copy the two
role directories into a fresh RAM-backed directory and point
`RUABENCH_SEED_CACHE_ROOT` there. Mount the seed read-only inside containers.
Each Chamber worker copies the roles into its own writable scratch `kit/`.
An empty `RUABENCH_KIT_CACHE` acts like an unset variable. A nonempty value
bypasses seeding and must be private to one worker. For scene-specific seeds,
put both roles under `$RUABENCH_SEED_CACHE_ROOT/kit-pick-parcel-single/` for
`ruabench-pick-parcel-single-w1`. This directory takes priority over the
generic roles at the root.

Offline C-TR-01 resets check for the Panda gripper in the wrist view. More
than 10% of the bottom quarter must have valid depth below 10 cm. If the
robot is missing, the adapter requests up to three fresh renders at the same
simulation time, then raises a reset error. No policy step is charged. If a
cold bootstrap fails this check, close the worker and repeat the reset with
the same writable cache before freezing it. Other tasks and online modes
skip this view-specific check.

## Observations, actions and scoring

* Each reset samples the supplied nonnegative seed. Follow the live instruction
  for episode-specific targets. RGB views are `external` and `wrist`, or
  `external`, `wrist_left` and `wrist_right` for two arms.
* Proprioception and actions use the same order. For each arm, supply absolute
  joint angles in radians followed by gripper width in metres or 22 Wave01
  joint angles in radians. Two-arm configurations use **right then left**.
  Panda has 8 values (width up to 0.08 m), dual ARX5 has 14 (0.088 m,
  including the shears control in task 58), FR3 has 29 and dual dexterous
  ARX5 has 56. Targets are clipped per joint within Chamber's scalar bounds.
* The default `adapter_kwargs.mode = "offline"` pauses physics between calls.
  `online_slow`, `online_medium` and `online_realtime` select upstream
  presets low (1/8 speed), medium (1/4) and realtime (1×). Simulation
  continues during inference in these modes. These are seeded SDK episodes,
  outside the frozen-layout leaderboard protocol.
* Each step returns RUABench's sparse reward and termination flags. The adapter
  counts executed SDK control actions. On termination or early submission it
  calls `finish()` once and caches the final SDK result. Verification
  reports binary `success`, the official 0–100 milestone `raw_score` (also
  `score`), and `reward` equal to 1 on success or the clipped fraction
  `raw_score / 100` otherwise. The step budget converts the
  upstream physics deadline to control steps.

## Complete inventory

Run `"$WORLD_PYTHON" generate_tasks.py` in this directory to regenerate
the tasks and the table from the official catalogue, and print a standalone
registry entry. Scene names follow the resolved SDK settings.

<!-- generated task inventory -->

| # | Official ID | Configuration | Scene | Robot | Steps |
|---|---|---|---|---|---:|
| 01 | C-TR-01 | [pick_parcel_single](tasks/ruabench-pick-parcel-single) | warehouse | panda | 3200 |
| 02 | C-TR-02 | [sort_parcels_single](tasks/ruabench-sort-parcels-single) | warehouse | panda | 3200 |
| 03 | W-U15 | [build_largest_number_single](tasks/ruabench-build-largest-number-single) | warehouse | panda | 4800 |
| 04 | W-U17 | [match_rod_and_groove_single](tasks/ruabench-match-rod-and-groove-single) | warehouse | panda | 3000 |
| 05 | W-U12 | [probe_buttons_single](tasks/ruabench-probe-buttons-single) | warehouse | panda | 2200 |
| 06 | F-DEV-01 | [fill_cup_single](tasks/ruabench-fill-cup-single) | home | panda | 1800 |
| 07 | D-LEAK-02 | [stop_leak_single](tasks/ruabench-stop-leak-single) | home | panda | 2200 |
| 08 | L-DISTILL-01 | [collect_distillate_single](tasks/ruabench-collect-distillate-single) | laboratory | panda | 3600 |
| 09 | W-U01 | [slice_banana_single](tasks/ruabench-slice-banana-single) | warehouse | panda | 2400 |
| 10 | W-U02 | [stack_bowls_single](tasks/ruabench-stack-bowls-single) | warehouse | panda | 2200 |
| 11 | W-U03 | [slot_tools_single](tasks/ruabench-slot-tools-single) | warehouse | panda | 3000 |
| 12 | W-U07 | [hang_mug_single](tasks/ruabench-hang-mug-single) | warehouse | panda | 2200 |
| 13 | W-U08 | [stamp_sheets_single](tasks/ruabench-stamp-sheets-single) | warehouse | panda | 3600 |
| 14 | W-U14 | [reload_order_single](tasks/ruabench-reload-order-single) | warehouse | panda | 2200 |
| 15 | L-TITRATE-01 | [titrate_solution_single](tasks/ruabench-titrate-solution-single) | laboratory | panda | 4800 |
| 16 | L-EXTRACT-01 | [separate_layers_single](tasks/ruabench-separate-layers-single) | laboratory | panda | 3000 |
| 17 | BOOK-EXTRACT-01 | [pull_yellow_book_single](tasks/ruabench-pull-yellow-book-single) | home | panda | 3600 |
| 18 | BASKET-RECOVER-01 | [catch_balls_single](tasks/ruabench-catch-balls-single) | home | panda | 1060 |
| 19 | COLD-RETRIEVE-01 | [fetch_iced_drink_single](tasks/ruabench-fetch-iced-drink-single) | home | panda | 4800 |
| 20 | CARTON-SHIP-01 | [pack_and_ship_carton_single](tasks/ruabench-pack-and-ship-carton-single) | warehouse | panda | 6000 |
| 21 | LID-PROP-01 | [fetch_wrench_single](tasks/ruabench-fetch-wrench-single) | home | panda | 7200 |
| 22 | WORD-ASSEMBLY-01 | [spell_rondo_single](tasks/ruabench-spell-rondo-single) | home | panda | 13000 |
| 23 | WIND-SHIELD-01 | [block_wind_single](tasks/ruabench-block-wind-single) | home | panda | 2400 |
| 24 | BALL-REFLECT-01 | [bank_ball_single](tasks/ruabench-bank-ball-single) | home | panda | 1900 |
| 25 | TRACK-CLEAR-01 | [clear_track_single](tasks/ruabench-clear-track-single) | home | panda | 3600 |
| 26 | CUP-SEARCH-01 | [find_ball_single](tasks/ruabench-find-ball-single) | home | panda | 1800 |
| 27 | PANCAKE-FLIP-01 | [sear_steak_single](tasks/ruabench-sear-steak-single) | home | panda | 3600 |
| 28 | R-FOAM-01 | [dose_antifoam_single](tasks/ruabench-dose-antifoam-single) | laboratory | panda | 3800 |
| 29 | R-PICKLE-01 | [derust_plate_single](tasks/ruabench-derust-plate-single) | laboratory | panda | 3600 |
| 30 | R-ELECTRORECOVERY-01 | [plate_copper_single](tasks/ruabench-plate-copper-single) | laboratory | panda | 8400 |
| 31 | R-IRON-OXYGEN-01 | [burn_iron_single](tasks/ruabench-burn-iron-single) | laboratory | panda | 6000 |
| 32 | L-CARBONATE-01 | [carbonate_limewater_single](tasks/ruabench-carbonate-limewater-single) | laboratory | panda | 1800 |
| 33 | TRACK-PACK-01 | [clear_and_pack_obstacles_single](tasks/ruabench-clear-and-pack-obstacles-single) | home | panda | 6000 |
| 34 | CUP-BOUNCE-01 | [bank_hidden_ball_single](tasks/ruabench-bank-hidden-ball-single) | home | panda | 2200 |
| 35 | C-ORDER-CARTON-LAPTOP | [pack_order_single](tasks/ruabench-pack-order-single) | warehouse | panda | 6000 |
| 36 | C-BOWL-SETS | [nest_bowl_sets_single](tasks/ruabench-nest-bowl-sets-single) | warehouse | panda | 4400 |
| 37 | C-EXTRACT-TITRATE | [separate_and_assay_sample_single](tasks/ruabench-separate-and-assay-sample-single) | laboratory | panda | 6000 |
| 38 | C-PICKLE-IRON-OXYGEN | [process_iron_wire_single](tasks/ruabench-process-iron-wire-single) | laboratory | panda | 7200 |
| 39 | DRAWER-DISPATCH-01 | [dispatch_parcels_single](tasks/ruabench-dispatch-parcels-single) | warehouse | panda | 4800 |
| 40 | W-CUP-RESCUE-01 | [rack_two_mugs_single](tasks/ruabench-rack-two-mugs-single) | warehouse | panda | 2400 |
| 41 | C-STEAK-SERVICE | [fetch_and_serve_steak_single](tasks/ruabench-fetch-and-serve-steak-single) | warehouse | panda | 2400 |
| 42 | C-PROP-TOOL-SORT-01 | [prop_and_sort_tools_single](tasks/ruabench-prop-and-sort-tools-single) | warehouse | panda | 12000 |
| 43 | B-TOOLBOX-01 | [fetch_tool_from_box_dual](tasks/ruabench-fetch-tool-from-box-dual) | warehouse | arx5 + arx5 | 1200 |
| 44 | B-LABEL-UP-03 | [flip_parcel_dual](tasks/ruabench-flip-parcel-dual) | warehouse | arx5 + arx5 | 1300 |
| 45 | B-COFFEE-01 | [brew_coffee_dual](tasks/ruabench-brew-coffee-dual) | home | arx5 + arx5 | 6000 |
| 46 | B-MATCH-LAMP-01 | [light_lamp_and_recycle_match_dual](tasks/ruabench-light-lamp-and-recycle-match-dual) | laboratory | arx5 + arx5 | 4800 |
| 47 | B-KIT-COMPLETE-01 | [complete_kit_dual](tasks/ruabench-complete-kit-dual) | warehouse | arx5 + arx5 | 3600 |
| 48 | B-ORDER-KIT-01 | [assemble_kit_dual](tasks/ruabench-assemble-kit-dual) | warehouse | arx5 + arx5 | 2400 |
| 49 | B-ROT-INSERT-01 | [insert_pins_dual](tasks/ruabench-insert-pins-dual) | warehouse | arx5 + arx5 | 300 |
| 50 | B-LEGO-PYRAMID-CONVEYOR-01 | [build_pyramid_dual](tasks/ruabench-build-pyramid-dual) | laboratory | arx5 + arx5 | 4800 |
| 51 | COLD-RETRIEVE-DUAL-01 | [fetch_iced_drink_dual](tasks/ruabench-fetch-iced-drink-dual) | home | arx5 + arx5 | 4800 |
| 52 | D-LEAK-02-DUAL | [stop_leak_dual](tasks/ruabench-stop-leak-dual) | home | arx5 + arx5 | 2200 |
| 53 | W-U02-DUAL | [stack_bowls_dual](tasks/ruabench-stack-bowls-dual) | warehouse | arx5 + arx5 | 2200 |
| 54 | W-U15-DUAL | [build_largest_number_dual](tasks/ruabench-build-largest-number-dual) | warehouse | arx5 + arx5 | 4800 |
| 55 | BOOK-EXTRACT-DUAL-01 | [pull_yellow_book_dual](tasks/ruabench-pull-yellow-book-dual) | home | arx5 + arx5 | 3600 |
| 56 | B-WORD-ASSEMBLY-01 | [spell_rondo_dual](tasks/ruabench-spell-rondo-dual) | home | arx5 + arx5 | 18000 |
| 57 | B-CUP-SEARCH-01 | [find_ball_dual](tasks/ruabench-find-ball-dual) | home | arx5 + arx5 | 1800 |
| 58 | B-TOMATO-CONVEYOR-01 | [harvest_tomato_dual](tasks/ruabench-harvest-tomato-dual) | laboratory | arx5 + arx5_harvest_shears | 600 |
| 59 | W-U08-DUAL | [stamp_sheets_dual](tasks/ruabench-stamp-sheets-dual) | warehouse | arx5 + arx5 | 3600 |
| 60 | B-TRAY-BALL-01 | [tilt_tray_dual](tasks/ruabench-tilt-tray-dual) | warehouse | arx5 + arx5 | 1600 |
| 61 | DX-EGG-01 | [load_eggs_dual_dex](tasks/ruabench-load-eggs-dual-dex) | home | arx5_sharpa_right + arx5_sharpa_left | 4800 |
| 62 | DX-JET-01 | [catch_jet_dual_dex](tasks/ruabench-catch-jet-dual-dex) | laboratory | arx5_sharpa_right + arx5_sharpa_left | 1300 |
| 63 | DX-PETRI-01 | [pour_agar_dual_dex](tasks/ruabench-pour-agar-dual-dex) | laboratory | arx5_sharpa_right + arx5_sharpa_left | 1000 |
| 64 | DX-TITRATE-01 | [swirl_flask_dual_dex](tasks/ruabench-swirl-flask-dual-dex) | laboratory | arx5_sharpa_right + arx5_sharpa_left | 3600 |
| 65 | DX-TEA-01 | [pour_tea_dual_dex](tasks/ruabench-pour-tea-dual-dex) | warehouse | arx5_sharpa_right + arx5_sharpa_left | 1300 |
| 66 | W-U15-DEX | [build_largest_number_single_dex](tasks/ruabench-build-largest-number-single-dex) | warehouse | fr3_sharpa | 4800 |
| 67 | D-LEAK-02-DEX | [stop_leak_single_dex](tasks/ruabench-stop-leak-single-dex) | home | fr3_sharpa | 2200 |
| 68 | W-U02-DEX | [stack_bowls_single_dex](tasks/ruabench-stack-bowls-single-dex) | warehouse | fr3_sharpa | 2200 |
| 69 | W-U08-DEX | [stamp_sheets_single_dex](tasks/ruabench-stamp-sheets-single-dex) | warehouse | fr3_sharpa | 3600 |
| 70 | BOOK-EXTRACT-01-DEX | [pull_yellow_book_single_dex](tasks/ruabench-pull-yellow-book-single-dex) | home | fr3_sharpa | 3600 |
| 71 | COLD-RETRIEVE-01-DEX | [fetch_iced_drink_single_dex](tasks/ruabench-fetch-iced-drink-single-dex) | home | fr3_sharpa | 4800 |
| 72 | WORD-ASSEMBLY-01-DEX | [spell_rondo_single_dex](tasks/ruabench-spell-rondo-single-dex) | home | fr3_sharpa | 13000 |
| 73 | CUP-SEARCH-01-DEX | [find_ball_single_dex](tasks/ruabench-find-ball-single-dex) | home | fr3_sharpa | 1800 |
