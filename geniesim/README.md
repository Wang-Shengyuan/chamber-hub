# Genie Sim 4 / RoboColiseum

The [pinned upstream checkout](https://github.com/AgibotTech/genie_sim/tree/ae14ebbae2ddaef81ad304ae8ec702c56c105a95)
contains 161 published task configurations. This dataset exposes 131 Isaac
tasks with native ADER checkers, comprising 6,602 finite episodes across
2,849 task-layout pairs. Within each task, seeds enumerate numeric layout
directories in order, then the problems in each layout. The episode count
includes every problem and wraps modulo that count.

| Included family | Tasks |
| --- | ---: |
| Instruction following | 10 |
| Manipulation | 10 |
| Spatial | 8 |
| Dexterous manipulation | 5 |
| Fine manipulation | 8 |
| Whole-body control | 8 |
| Cross-embodiment | 24 |
| Robustness | 50 |
| G1 sim-to-real | 8 |

All 131 configurations set `enable_ros: false`. The image supplies ROS
libraries but no ROS daemon or policy server is needed. The eight G1
sim-to-real tasks run the simulation side only. The other 30 configurations
comprise 25 unscored Sandbox tasks and five tasks using different runtimes.
Cloth hanger, drawstring bag and fold cloth require libuipc. Wok flip uses
Newton. The MuJoCo Rubik's cube package also lacks the README required by
its manifest. These five lack the Isaac problems/scene interface used here.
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
python prepare.py
python prepare.py --verify-only
```

[prepare.py](prepare.py) uses the upstream downloader for 5,843 files from
[GenieSimAssets](https://huggingface.co/datasets/agibot-world/GenieSimAssets/tree/12f41e388a953cc2aeb0fe5b8eb516750c8321d9).
The upstream index targets an older checkout. Nine of the 131 configs
(including all eight G1 sim-to-real configs) are absent from that selection.
[supplement.json](supplement.json) pins 147 more files by name, size and SHA-256
from asset revision `34e5a838eaf4a1fa69d947c395bc8f44bc0cda56`. Both sets are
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

## Observations and grading

Kit runs on the main thread and pauses physics between requests. Each
submitted action chunk counts as one policy dispatch for upstream budget
monitors. The public snapshot exposes aligned RGB and axial depth in metres,
OpenCV camera-to-world calibration, joint positions, grippers and world-frame
end-effector poses in XYZ + WXYZ order. Zero depth denotes invalid pixels.

The verifier evaluates the final frame with the native task tree.
Success follows the official E2E flag. Raw score is mean native step progress
and reward is one on success, otherwise that progress. No object poses or
checker state are supplied to the agent.

The inventory audit checked problem counts against instructions, nonempty
action trees, score layouts, robot profiles and direct scene references for
all 131 tasks. Live reset, step and grade tests sampled nine tasks across
all eight robot configuration files. They do not certify every USD
composition, seed or successful solve.
In particular, the popcorn scene reached reset, step and grade but emitted
PhysX contact memory warnings. Its contact fidelity remains unverified.
