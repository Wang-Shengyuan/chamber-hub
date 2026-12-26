# Chamber Hub

Decoupled benchmark registry for [Chamber Framework 0.1.0](https://github.com/tsinghua-fib-lab/chamber), compatible with
Harbor-style `registry.json` (`chamber datasets list --registry ./chamber-hub`).
Clone with symlinks enabled. All suites wrap official interactive environments and
verifiers directly—zero offline HDF5 demonstration datasets required.

| Dataset | Version | Simulator | Adapter | Tasks | Guide |
| --- | --- | --- | --- | ---: | --- |
| `libero` (`spatial`/`object`/`goal`/`10`/`90`) | `1.0` | MuJoCo | `libero/adapter.py` (78 LoC) | 130 | [libero/README.md](libero/README.md) |
| `libero-plus` | `1.0` | MuJoCo | `libero-plus/adapter.py` | 28 (10,030 variants) | [Guide](libero-plus/README.md) |
| `libero-pro` | `1.0` | MuJoCo | `libero-pro/adapter.py` | 1,059 (52,950 episodes) | [Guide](libero-pro/README.md) |
| `maniskill3` | `1.0` | SAPIEN | built-in `gymnasium` (0 LoC) | 44 | [maniskill3/README.md](maniskill3/README.md) |
| `robocasa` | `1.0` | MuJoCo | `robocasa/adapter.py` (79 LoC) | 370 (365 unique) | [robocasa/README.md](robocasa/README.md) |
| `robotwin` | `2.0` | SAPIEN | `robotwin/adapter.py` (132 LoC) | 50 | [robotwin/README.md](robotwin/README.md) |
| `robodojo` | `1.0` | Isaac Sim 5.1 | `robodojo/adapter.py` (126 LoC) | 54 | [robodojo/README.md](robodojo/README.md) |
| `mind2act` | `1.0` | Isaac Sim 5.1 | `mind2act/adapter.py` (166 LoC) | 24 (720 layouts) | [mind2act/README.md](mind2act/README.md) |
| `ruabench` | `0.2.0` | Isaac Sim 5.1 + Isaac Lab 2.3 | `ruabench/adapter.py` (113 LoC) | 73 (65 tasks) | [ruabench/README.md](ruabench/README.md) |
| `robowild` | `1.0` | Isaac Sim 6.0.1 + Newton | `robowild/adapter.py` (110 LoC) | 341 | [robowild/README.md](robowild/README.md) |
| `geniesim` | `4.0` | Isaac Sim | `geniesim/adapter.py` | 131 | [Guide](geniesim/README.md) |
| `robolab120` | `0.3.3` | Isaac Sim 5.1 | `robolab120/adapter.py` | 120 | [Guide](robolab120/README.md) |
| `instructmove` | `1.0` | Isaac Sim 5.1 | `instructmove/adapter.py` | 9 (900 episodes) | [Guide](instructmove/README.md) |

The registry contains **18 datasets and 2,433 distinct task paths** across 13 benchmarks.
The five individual LIBERO suite entries share task paths with the full dataset.

## Quickstart

```sh
chamber datasets list --registry ./chamber-hub
export CHAMBER_REGISTRY="$PWD/chamber-hub"
# Pick any benchmark & pass its isolated simulator Python via --world-python:
chamber run -d robocasa@1.0 -t '*closeoven*' --mode eval --env local --gpu-ids 0 --world-python "$WORLD_PYTHON" -a random -k 2
chamber run -d robotwin@2.0 -t '*lift-pot*' --mode rl -c run.json --world-python "$WORLD_PYTHON" -a random -k 4
chamber run -d robodojo@1.0 -t '*stack-blocks*' --mode eval --env local --gpu-ids 0 --world-python "$WORLD_PYTHON" -a random -k 1
chamber run -d mind2act@1.0 -t '*cp02-easy*' --mode eval --env local --gpu-ids 0 --world-python "$WORLD_PYTHON" -a random -k 1
chamber run -d ruabench@0.2.0 -t '*pick-parcel*' --mode eval --env local --gpu-ids 0 --world-python "$WORLD_PYTHON" -a random -k 1
chamber run -d robowild@1.0 -t '*dexmate-01-01*' --mode eval --env local --gpu-ids 0 --world-python "$WORLD_PYTHON" -a random -k 1
```

See each benchmark's `README.md` above for pinned runtime dependencies, asset paths,
and reference `Dockerfile`.

## ManiSkill3 quickstart

Install the Chamber host wheel with Gymnasium Dict action support. Set WORLD_PYTHON
to a Python 3.12 interpreter with the [worker dependencies](maniskill3/Dockerfile).
Use an NVIDIA GPU with Vulkan support. From the parent of this checkout, run

```sh
export CHAMBER_REGISTRY="$PWD/chamber-hub"
export CHAMBER_GPU_IDS=4 CUDA_VISIBLE_DEVICES=4
chamber lint ./chamber-hub/maniskill3/tasks/*
chamber run -d maniskill3@1.0 -t maniskill3-pickcube --mode eval --env local \
  --world-python "$WORLD_PYTHON" -a random -k 2
printf '%s\n' '{"workers":2,"sim_gpus":"4"}' > maniskill3-rl.json
chamber run -d maniskill3@1.0 -t maniskill3-pickcube --mode rl -c maniskill3-rl.json \
  --world-python "$WORLD_PYTHON" -a random -k 4
```

Replace 4 with your idle GPU index. For the two-arm handoff select
`maniskill3-tworobotpickcube`. The built-in Gymnasium adapter loads
`mani_skill.envs:<id>` via Gymnasium's module registration syntax. Each worker
uses CPU physics, GPU RGB rendering and the official
controller and episode limit. Two-arm actions concatenate the two 8-value
vectors in Gymnasium space order. Grades use the environment's success flag.

The [task list](maniskill3/generate_tasks.py) covers 44 environments, including
four real-texture scenes. See [asset setup and scoring limits](maniskill3/README.md)
before running the full suite. PickClutterYCB always reports failure in 3.0.1.
Regenerate with `python3 chamber-hub/maniskill3/generate_tasks.py`.
Build the optional worker with
`docker build -t chamber-maniskill3:1.0 chamber-hub/maniskill3`.

## LIBERO local run

Install the Chamber wheel in the host environment. Point WORLD_PYTHON at a separate
Python 3.12 environment containing the [official LIBERO checkout](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01)
on its import path, including the assets, BDDL files and initial states. See the
[Dockerfile](libero/Dockerfile) for simulator dependencies. Use an idle EGL GPU.

```sh
chamber datasets list --registry ./chamber-hub
export CHAMBER_REGISTRY="$PWD/chamber-hub"
export CHAMBER_GPU_IDS=4 CUDA_VISIBLE_DEVICES=4 MUJOCO_EGL_DEVICE_ID=4
chamber lint ./chamber-hub/libero/tasks/*/*
chamber run -d libero-spatial@1.0 -t '*0*' --mode eval --env local \
  --world-python "$WORLD_PYTHON" -a random -k 2
printf '%s\n' '{"workers":2,"sim_gpus":"4"}' > libero-rl.json
chamber run -d libero-spatial@1.0 -t '*0*' --mode rl -c libero-rl.json \
  --world-python "$WORLD_PYTHON" -a random -k 4
```

Replace 4 with your GPU index throughout. Local execution runs trusted code directly.
Omit the task filter to select all ten spatial tasks. Chamber's default budget is 300
actions. Random rollouts check execution and grading, not policy quality.

## LIBERO simulator and regeneration

Build the optional NVIDIA EGL worker image with
`docker build -t chamber-libero:1.0 ./chamber-hub/libero`. Chamber mounts the
adapter and task files into the worker. Run
`"$WORLD_PYTHON" ./chamber-hub/libero/generate_tasks.py` to regenerate the
registry, suite views and instructions from upstream task order 0.

Task IDs are zero-based. The seed selects an official state modulo the number
available, followed by ten settling steps. Observations include upright RGB
agent and wrist views, end-effector position, quaternion and gripper joint
positions. The seven actions control translation, rotation and gripper.
Only the simulator's `check_success()` determines the binary grade.
