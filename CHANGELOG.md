# Changelog

All notable changes to **Chamber Hub** are documented here and published on
[GitHub Releases](https://github.com/tsinghua-fib-lab/chamber-hub/releases).

## [v0.1.6](https://github.com/tsinghua-fib-lab/chamber-hub/releases/tag/v0.1.6) — 2026-12-27

### Highlights
- **RoboDojo (#15)** — Local policies can run without the optional `client_server` submodule. Startup failures now print their traceback before Isaac Sim shuts down.
- **RUA-Bench (#16)** — With Chamber v0.1.5, dynamic tasks allow up to 900 seconds for `env.finish()` via `runtime.verify_timeout_s`.

### Refresh Local Tasks
```bash
chamber datasets pull robodojo@1.0 --force
chamber datasets pull ruabench@0.2.0 --force
```

---

## [v0.1.5](https://github.com/tsinghua-fib-lab/chamber-hub/releases/tag/v0.1.5) — 2026-12-27

### Highlights
- **Official Protocol Alignment Across All 6 Core Benchmarks (#5, #7, #8, #9, #10, #11, #12, #13)**:
  - **RoboCasa 1.0.1**: Upgraded all 370 tasks to official RoboCasa 1.0.1 (`8471065f`) with build-time `check_prepare_coffee.py`, explicit `official_fields = { split = "pretrain" }`, `state_field = "trial_index"`, `allow_diagnostic_out_of_range = true`, and strict conflict-before-split metric validation.
  - **RoboDojo**: Aligned official scoring (`score = 100` on success, order-independent layout/seed/group indexing, bijective `layout` ↔ `layout_index` handling for skipped layouts), exposed detailed public instructions, and pruned invalid layouts to the official 2,100-episode evaluation set.
  - **RoboTwin 2.0**: Restored native interpolation success latching, exposed public A/B targets and 0.12 m TCP offset, added expert-screened scene manifest generation with recomputed ordered SHA-256 digest verification, and enforced strict Easy/Hard separation.
  - **GenieSim / RoboColiseum**: Aligned native stage horizons across all 136 tasks (including 45 configs > 1,200 steps), fixed full-trajectory-then-slice truncation, camera-perturbation depth suppression, paper-exact episode weighting, mid-command `stop_on_success`, warm-reset eval-tree cancellation & RNG restoration, explicit `layout_index` + `wrap_seed = true`, static `score_fields.py` imports tracked by Chamber content locks, and clean Season I/G1 `diagnostic_only` vs Season II missing-budget enforcement.
  - **RUA-Bench**: Enabled planner by default (`WITH_PLANNER=1`) with upfront availability checks, clean SDK environment wrapping (removing private monkeypatching), actual SDK physics step accounting, single terminal `finish()`, frozen blind evaluation, and recoverable pre-motion IK rejection.
  - **LIBERO & LIBERO-PRO**: Restored global RNG state cleanly on normal and exceptional exits, enforced strict `[0, 50)` unique `init_state_idx` verification, and enabled `wrap_seed = true` for wrapped diagnostic seeds.
- **CI & Cross-Repo Contract Verification (#5, #6, #12)**:
  - Enabled `push: main` + `pull_request` CI with SHA-pinned actions and added `tests/test_worker_env_contracts.py` validating `WorkerSpec.from_task` and secret isolation across all 18 datasets (2,438 unique tasks).

### Refresh Local Tasks
```bash
chamber datasets pull libero@1.0 --force
chamber datasets pull robotwin@2.0 --force
chamber datasets pull robocasa@1.0.1 --force
chamber datasets pull robodojo@1.0 --force
chamber datasets pull ruabench@1.0 --force
chamber datasets pull geniesim@4.0 --force
```

---

## [v0.1.4](https://github.com/tsinghua-fib-lab/chamber-hub/releases/tag/v0.1.4) — 2026-12-27

### Highlights
- **Official `metric.py` Scoring & Leaderboard Splits for 6 Core Benchmarks**: Added Harbor-style `-i/-o` `metric.py` scripts and leaderboard metadata for `libero`, `robocasa` (official 50-task RoboCasa365 split & `pretrain` kitchens), `robotwin`, `robodojo` (42 logical tasks / 5-dimension equal-weight macro mean), `ruabench` (73 configs / 5 tracks, explicit offline labeling), and `geniesim` (Season I 78 & Season II 50 equal-weight 4-track scores with native `POLICY_BUDGET_WEIGHTED` passthrough across both Isaac and Wuji adapters).
- **Unified `vlm-tools` Upstream EE/IK & Calibrated Depth Hooks**: Wired all 6 core benchmark adapters to delegate `move_eef` / `wait_steps` / `move_base` / `set_hand` to upstream native EE/IK controllers and verified sub-mm camera deprojection conventions (including RoboTwin `world_to_cam` inversion).
- **Reproducibility & RL Ergonomics**:
  - Merged deterministic fixture seeding (`np.random.seed(0)`) for LIBERO & LIBERO-PRO (#2) and OpenVLA per-suite `max_steps` (`220/280/300/520/400`) for LIBERO & LIBERO-Plus (#4).
  - Fixed `LiberoWorld.hold_action()` to return `[0.0] * 7` (preserving current Robosuite 1.4.0 `PandaGripper` target instead of opening).
  - Added decoupled `scene_seed` and fail-closed `allowed_seed_range` bounds to `RoboTwinWorld.reset()`.
  - Added CPU-only PR CI (`.github/workflows/ci.yml`) and documented release commit pinning in `registry.toml`.

### Refresh Local Tasks
```bash
chamber datasets pull libero@1.0 --force
chamber datasets pull robotwin@2.0 --force
chamber datasets pull robocasa@1.0 --force
chamber datasets pull geniesim@4.0 --force
```

---

## [v0.1.3](https://github.com/tsinghua-fib-lab/chamber-hub/releases/tag/v0.1.3) — 2026-12-26

### Highlights
- **100% RoboColiseum Coverage (Season I 78/78 + Season II 50/50 = 128/128)**: Added the remaining 5 non-PhysX Season II `dexmanip` Wuji 5-finger tasks to `geniesim@4.0` (136 tasks / 6,652 episodes total across all 128 RoboColiseum tasks + 8 G1 sim-to-real tasks; catalog total now 2,438 tasks):
  - **`libuipc` deformable physics (3 tasks)**: `g2crsbwuji_dexmanip_cloth_hanger`, `g2crsbwuji_dexmanip_drawstring_bag`, `g2crsbwuji_dexmanip_fold_cloth`
  - **`Newton` MJWarp + XPBD physics (1 task)**: `g2crsbwuji_dexmanip_wok_flip`
  - **`MuJoCo` + Isaac RTX rendering (1 task)**: `g2crsbwuji_dexmanip_rubik_cube_solve`
- **Modular Multi-Engine Wuji Architecture**: Split native solver drivers (`geniesim/wuji_physics.py`), main-thread reusable Kit RTX renderer (`geniesim/wuji_render.py`), and unified Chamber `World` wrapper (`geniesim/wuji.py`) with zero changes to Chamber core and zero regressions on the 131 existing Isaac tasks.
- **Asset Pinning & Live RTX 5090 Verification**: Pinned the missing native Rubik package `README.md` by SHA-256 in `geniesim/supplement.json` (5,991 verified assets total) and verified all 5 new tasks plus Isaac `stack_bowls` end-to-end (`reset(0) → step_chunk → verify → reset(1) → close`) on RTX 5090.

### Refresh Local Tasks
```bash
chamber datasets pull geniesim@4.0 --force
```

---

## [v0.1.2](https://github.com/tsinghua-fib-lab/chamber-hub/releases/tag/v0.1.2) — 2026-12-26

### Highlights
- **Configurable LIBERO Reset Bounds & Camera Conventions**: Added `init_state_idx`, `allowed_init_range`, `camera_depths=False`, `principal_point="pixel_center"`, and `stop_on_success=False` with strict consecutive `terminal_hold_steps` verification.
- **Idempotent Grading**: Cached terminal `verify()` results in `LiberoWorld.grade()`.

---

## [v0.1.1](https://github.com/tsinghua-fib-lab/chamber-hub/releases/tag/v0.1.1) — 2026-12-26

### Highlights
- **Reproducible Git-Backed Registry**: Added `registry.toml` and reproducible `registry.json` supporting zero-clone sparse-checkout pulls from `chamber datasets pull`.
- **Simulator GPU Matrix**: Added explicit `Simulator GPU` hardware column distinguishing RTX RT-Core benchmarks (Isaac Sim / Genie Sim) from datacenter-GPU-compatible benchmarks (A100/A800/H100).

---

## [v0.1.0](https://github.com/tsinghua-fib-lab/chamber-hub/releases/tag/v0.1.0) — 2026-12-26

### Highlights
- Initial public release of **Chamber Hub** containing 18 benchmark suites across LIBERO, Genie Sim 4 (RoboColiseum), ManiSkill, RoboTwin, BEHAVIOR, SimplerEnv, and more.
