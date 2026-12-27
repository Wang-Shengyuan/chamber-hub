# Changelog

All notable changes to **Chamber Hub** are documented here and published on
[GitHub Releases](https://github.com/tsinghua-fib-lab/chamber-hub/releases).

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
