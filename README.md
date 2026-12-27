# Chamber Hub

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/tsinghua-fib-lab/chamber-hub?label=release)](https://github.com/tsinghua-fib-lab/chamber-hub/releases)
[![Changelog](https://img.shields.io/badge/changelog-CHANGELOG.md-informational.svg)](CHANGELOG.md)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-13%20suites%20%2F%202%2C438%20tasks-brightgreen.svg)](registry.json)

Official decoupled benchmark registry for
[Chamber](https://github.com/tsinghua-fib-lab/chamber): **13 embodied
benchmarks, 18 dataset suites, and 2,438 interactive tasks** with official
simulator adapters, setup guides, and native verifiers.

> **Active Development — Issues & New Benchmarks Welcome!**
> Chamber Hub is actively growing. If you hit any simulator setup friction,
> adapter discrepancy, missing asset, or want to request/contribute a new
> embodied benchmark, please [open a Hub issue](https://github.com/tsinghua-fib-lab/chamber-hub/issues)
> (or a [Chamber issue](https://github.com/tsinghua-fib-lab/chamber/issues) for
> CLI, GPU scheduling, or sandbox problems).

## Zero-clone usage vs. local clone

**Online (recommended).** With Git and Python 3.12+, install the CLI and browse the
catalog. Neither repository needs a manual clone.

```bash
uv tool install git+https://github.com/tsinghua-fib-lab/chamber.git
chamber datasets list
chamber datasets show libero-spatial@1.0
```

`list` downloads only the catalog. `show`, `pull` and `run` fetch the selected
benchmark and shared files into `~/.cache/chamber/` on first use. To run one
task, follow the [LIBERO setup](libero/README.md) to set `WORLD_PYTHON`, then run

```bash
chamber run -d libero-spatial@1.0 -t libero-spatial-0 --mode eval --env local \
  --world-python "$WORLD_PYTHON" -a random -k 2
```

**Offline or contributing.** Clone once while connected. For an air-gapped host,
transfer the complete tree with symlinks preserved and run the export on that host.

```bash
git clone https://github.com/tsinghua-fib-lab/chamber-hub.git
export CHAMBER_REGISTRY="$PWD/chamber-hub"
```

Existing dataset directories are read in place with no Hub network access.
Stage simulator packages, images and assets separately. Use `unset CHAMBER_REGISTRY`
to restore the public catalog or `export CHAMBER_REGISTRY=""` to disable Hub lookup.

## Choose a benchmark

The [registry](registry.json) contains **13 benchmarks, 18 dataset names and
2,438 distinct task paths**. Counts below refer to task directories. Episodes
can vary by seed, layout or perturbation.

> **GPU Hardware Requirement:** Benchmarks marked **RTX GPU (RT Cores)** use
> NVIDIA Isaac Sim's RTX renderer and **cannot run on non-RTX training GPUs
> (A100 / A800 / H100 / H800 / H200)**. Run those on an RTX host (RTX 4090 /
> 5090 / L40S / RTX PRO 6000) and pair it with your A800/H100 model server via
> [Disaggregated mode](https://github.com/tsinghua-fib-lab/chamber#2-disaggregated-evaluation--rl-separate-model-gpus--simulator-gpus).
> Only **MuJoCo** and raster **SAPIEN** suites support colocated eval on A100/A800/H100.

| Setup guide | Dataset argument | Simulator | Simulator GPU | Tasks |
| --- | --- | --- | --- | ---: |
| [LIBERO](libero/README.md) | `-d libero@1.0` | MuJoCo (EGL) | Any NVIDIA GPU (A800/H100/RTX) | 130 |
| [LIBERO-Plus](libero-plus/README.md) | `-d libero-plus@1.0` | MuJoCo (EGL) | Any NVIDIA GPU (A800/H100/RTX) | 28 |
| [LIBERO-PRO](libero-pro/README.md) | `-d libero-pro@1.0` | MuJoCo (EGL) | Any NVIDIA GPU (A800/H100/RTX) | 1,059 |
| [ManiSkill3](maniskill3/README.md) | `-d maniskill3@1.0` | SAPIEN (Vulkan) | Any NVIDIA GPU (Vulkan) | 44 |
| [RoboCasa](robocasa/README.md) | `-d robocasa@1.0.1` | MuJoCo (EGL) | Any NVIDIA GPU (A800/H100/RTX) | 370 |
| [RoboTwin](robotwin/README.md) | `-d robotwin@2.0` | SAPIEN (Vulkan) | Any NVIDIA GPU (raster; RTX for ray-tracing) | 50 |
| [RoboDojo](robodojo/README.md) | `-d robodojo@1.0` | Isaac Sim 5.1 | **RTX GPU (RT Cores)** | 54 |
| [Mind2Act](mind2act/README.md) | `-d mind2act@1.0` | Isaac Sim 5.1 | **RTX GPU (RT Cores)** | 24 |
| [RUA-Bench](ruabench/README.md) | `-d ruabench@0.2.0` | Isaac Sim 5.1 + Isaac Lab 2.3 | **RTX GPU (RT Cores)** | 73 |
| [RoboWild](robowild/README.md) | `-d robowild@1.0` | Isaac Sim 6.0.1 + Newton | **RTX GPU (RT Cores)** | 341 |
| [Genie Sim 4](geniesim/README.md) | `-d geniesim@4.0` | Isaac Sim 6.2, libuipc, Newton, MuJoCo | **RTX GPU (RT Cores)** | 136 |
| [RoboLab120](robolab120/README.md) | `-d robolab120@0.3.3` | Isaac Sim 5.1 | **RTX GPU (RT Cores)** | 120 |
| [InstructMove](instructmove/README.md) | `-d instructmove@1.0` | Isaac Sim 5.1 | **RTX GPU (RT Cores)** | 9 |

Five LIBERO subsets reuse the same tasks and adapter. Select one with
`-d libero-spatial@1.0`, `-d libero-object@1.0`, `-d libero-goal@1.0`,
`-d libero-10@1.0` (10 tasks each) or `-d libero-90@1.0` (90 tasks).

## Run a simulator

`-t` filters tasks by name or glob. `-k` sets episodes per selected task (or use
`--all-episodes` to run every finite seed). Start with `-a random` to check
setup, then [connect your model](https://github.com/tsinghua-fib-lab/chamber#how-to-evaluate-your-own-model).
For guidance on **colocated (same-GPU) vs. disaggregated (separate sim/model
GPUs) deployment and `--calibrate-vram` sizing**, see
[Deployment Topologies & Resource Management](https://github.com/tsinghua-fib-lab/chamber#deployment-topologies--resource-management).
Append `--print-config` to inspect the plan without launching workers.

**Local Python.** Follow the [RoboTwin guide](robotwin/README.md) to prepare
`ROBOTWIN_ROOT` and the simulator interpreter. For four rollouts on one warm worker

```bash
chamber run -d robotwin@2.0 -t robotwin-lift-pot --mode rl --sandbox local \
  --world-python "$CHAMBER_WORLD_PYTHON" --workers 1 -a random -k 4
```

**Daemonless OCI.** Genie Sim lists all 128 RoboColiseum tasks (Season I
78/78 and Season II 50/50) plus eight G1 simulation tasks. The five
non-PhysX Wuji tasks and the Isaac stack-bowls task passed the
[RTX 5090 smoke test](geniesim/README.md#observations-and-grading).
On a Linux NVIDIA host, locate the cached directory with
`chamber datasets pull geniesim@4.0`. Follow the [Genie Sim setup](geniesim/README.md#setup)
from that directory to prepare the source and assets. The [manifest](geniesim/dataset.toml)
pins the worker image. Keep the exported variables in your shell.

```bash
chamber run -d geniesim@4.0 -t g2op_if_pick_block_color --mode eval \
  --sandbox oci --gpu-ids 0 -a random -k 1
```

### ManiSkill3 quickstart

Use the [worker dependencies](maniskill3/Dockerfile) and [assets](maniskill3/README.md)
with an NVIDIA GPU and Vulkan. Set `WORLD_PYTHON` to the ManiSkill interpreter.

```bash
chamber run -d maniskill3@1.0 -t maniskill3-pickcube --mode eval --env local \
  --world-python "$WORLD_PYTHON" -a random -k 2
```

## Contributing and filing adapter issues

Work in a local clone. Keep tasks under their benchmark, preserve suite links,
and document simulator versions, asset preparation and grading. After running
a task generator, rebuild and check the catalog from the Hub root.

```bash
chamber datasets registry
chamber datasets registry --check
```

The builder reads [registry.toml](registry.toml) for the published Git URL and
resolves task links to canonical paths. New pulls use the default branch
unless a release is pinned. To publish a pinned catalog, first commit the
dataset changes, then set `commit = "<dataset commit SHA>"` in `registry.toml`
and rebuild. For a separate release artifact, pass `--commit <SHA>` to both
the build and check commands. The builder never infers a pin from its own HEAD.
Refresh a cached copy with `chamber datasets pull libero-spatial@1.0 --force`.

Report task, adapter, grading or asset problems in [Hub issues](https://github.com/tsinghua-fib-lab/chamber-hub/issues).
Include the dataset version, task, seed, simulator version and a minimal command
with credentials removed. Send CLI, scheduling and sandbox problems to
[Chamber issues](https://github.com/tsinghua-fib-lab/chamber/issues).
