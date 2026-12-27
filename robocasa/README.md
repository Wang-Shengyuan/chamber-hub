# RoboCasa kitchens

This suite exposes 370 registered environments from [RoboCasa 1.0.1](https://github.com/robocasa/robocasa/tree/8471065f52d088a0070d310c0d6ed599d099089e).
There are **365 distinct tasks** (65 atomic and 300 composite), plus five
runnable atomic parent classes. Their default behaviors duplicate OpenDrawer
(ManipulateDrawer), TurnOnSinkFaucet (ManipulateSinkFaucet), TurnOnStove
(ManipulateStoveKnob), TurnOnMicrowave (MicrowavePressButton) and CoffeeServeMug
(PickPlaceCoffee). Exclude those five parent names when averaging the 365 tasks.

Of 374 kitchen registrations, Kitchen has no task goal. ManipulateLowerDoor,
OpenDropDownDoor and CloseDropDownDoor require a fixture ID and are represented
by their concrete children. Upstream also omits MG_Robocasa_Env, PickPlace,
ManipulateDoor, OpenDoor and CloseDoor from its kitchen registry.
The generator reads only Python metadata, including official horizons where
available. Other tasks use Kitchen's default 1,000 steps. No demonstrations
are needed.

## Multi-task evaluation

Select `--tag leaderboard_50` for the [leaderboard](https://robocasa.ai/leaderboard).
The [upstream TARGET_TASKS](https://github.com/robocasa/robocasa/blob/8471065f52d088a0070d310c0d6ed599d099089e/robocasa/utils/dataset_registry.py)
define 18 atomic seen, 16 composite seen and 16 composite unseen tasks.
Use trial indices 0–49 for each selected task (2,500 episodes). The declared
50 slots measure coverage of this protocol. The sampler still accepts arbitrary
seeds for diagnostics, so seeds outside this range can select different kitchens
even when Chamber counts them towards the same slot.
Average the 50 task success rates equally. The adapter passes
`split="pretrain"` to create_env by default. Set `adapter_kwargs.split`
to `"target"` or `"all"` for other kitchen distributions.

The simulator and task horizons follow the [1.0.1 leaderboard](https://github.com/robocasa-benchmark/leaderboard).
In `PrepareCoffee`, the mug must already be under the dispenser when the
machine first turns on. The image build tests both orders against the native
checker. Blind agent sessions keep live success and reward private.

## Runtime

Build the reference image from this directory with
`docker build -t chamber-robocasa:1.0.1 .` on an NVIDIA Linux host. For a local
worker use Python 3.12 with the sources and dependencies pinned in the
[Dockerfile](Dockerfile). The PyPI robosuite 1.5.2 wheel lacks the constructor
option used by RoboCasa. Keep the two upstream source roots on PYTHONPATH.

RoboCasa resolves resources at import time. Move its bundled
`robocasa/models/assets` tree to the desired writable ROBOCASA_ASSET_ROOT
and symlink the original location to it before downloading. The Dockerfile
uses the upstream Box version of `python -m robocasa.scripts.download_kitchen_assets`
because the original Lightwheel ZIPs were removed from the default Hugging Face
revision. Allow 24 GB for extracted assets plus temporary download space.

From this directory, using Chamber 0.1.0 and an isolated simulator interpreter
in WORLD_PYTHON, run

```sh
chamber lint tasks/*
chamber run -p tasks/robocasa-closeoven --mode eval --env local \
  --world-python "$WORLD_PYTHON" -a random -k 2
```

Set CUDA_VISIBLE_DEVICES, MUJOCO_EGL_DEVICE_ID and CHAMBER_GPU_IDS to the
same physical GPU index. For warm rollouts pass `--mode rl -k 4 -c run.json`
with `{"workers":2,"sim_gpus":"7"}` for GPU 7.

## Interface

Reset reconstructs the seeded simulator inside the worker. The episode
instruction comes from `get_ep_meta()["lang"]`. Observations contain left,
right and wrist RGB views, plus gripper positions, base pose and relative
end-effector pose. Use PandaOmron's 12 normalized action values in robosuite
order (arm pose delta, gripper, four mobile manipulation controls and mode).
The environment supplies sparse reward and `_check_success()` supplies the
grade. Chamber enforces the episode limit.

Run `python generate_tasks.py` in the simulator environment to regenerate
the task files. Run `python generate_tasks.py --registry` with any Python
3.12 interpreter to emit the full registry entry on stdout. Neither command
edits the shared registry.
