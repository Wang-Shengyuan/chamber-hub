# RoboCasa kitchens

This suite exposes 370 registered environments from [RoboCasa v1.0](https://github.com/robocasa/robocasa/tree/v1.0).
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
The [upstream TARGET_TASKS](https://github.com/robocasa/robocasa/blob/main/robocasa/utils/dataset_registry.py)
define 18 atomic seen, 16 composite seen and 16 composite unseen tasks.
Average the 50 task success rates equally. The adapter passes
`split="pretrain"` to create_env by default. Set `adapter_kwargs.split`
to `"target"` or `"all"` for other kitchen distributions.

The reference image still pins [1.0.0](https://github.com/robocasa/robocasa/blob/v1.0/robocasa/utils/dataset_registry.py).
The 50 target task files use the [1.0.1 leaderboard](https://github.com/robocasa-benchmark/leaderboard)
step limits (50% longer), enforced by Chamber even with the pinned image.
Other environments retain their 1.0.0 limits. The generator handles both
registry versions without applying the increase twice. Matching horizons
alone does not establish simulator version parity.

## Runtime

Build the reference image from this directory with
`docker build -t chamber-robocasa:1.0 .` on an NVIDIA Linux host. For a local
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
