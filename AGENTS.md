# Chamber Hub Agent & Contributor Guidelines

## Platform Scope
- Benchmarks run on Linux with NVIDIA GPUs (MuJoCo/EGL, SAPIEN/Vulkan, or RTX GPUs for Isaac Sim suites). Native Windows is not supported (use WSL2).

## Benchmark & Scoring Invariants
- Keep task counts, episode spaces, action budgets (`max_steps` excluding settle steps), camera/depth calibrations, and `metric.py` formulas faithfully aligned with each benchmark's official protocol.
- Adapters must isolate any global RNG mutations (`try...finally` save/restore) and guarantee deterministic cold vs. warm reset equivalence (`chamber verify-warm-reset`).
- `metric.py` must be strictly order-independent across shard merges and handle failed/missing episodes using planned metadata (never silently drop failures or fall back to a wrong difficulty/suite bucket).
- Keep `registry.json` and `registry.toml` in sync with benchmark definitions.

## Standard Verification Commands
- Lint: `ruff check .`
- Unit & official scoring tests: `pytest -q`
- Registry integrity check: `CHAMBER_REGISTRY=$PWD chamber datasets registry --check`

## PR & Real-Machine Gate
- Never push directly to `main`; always open a PR and confirm green GitHub CI (`pull_request` + post-merge `push: main`).
- Any PR modifying simulator adapters, task configs, action budgets, or `vlm-tools` motion/calibration MUST pass real Linux + NVIDIA GPU verification (cold/warm determinism + `chamber score` check) before merging.
- Distill every real bug caught into a fast automated regression test in `tests/`.
