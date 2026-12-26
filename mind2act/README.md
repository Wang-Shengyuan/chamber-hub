# Mind2Act Mini World

The [official Mini World release](https://github.com/Mind2Act-Benchmark/Mind2Act_World/blob/ce6c471c55ccf180ebed2e6499d0cafff334b6ef/docs/mini-world.md)
opens eight tasks across easy, medium and hard. Each of the 24 Chamber directories
selects 30 layouts by `seed % 30`. Seeds 0–14 select Clean pair indices 0–14.
Seeds 15–29 select their Random counterparts, including the official variation
manifest. Running seeds 0–29 once per directory covers all 720 episodes.
The other 22 tasks in the 30-task benchmark are held out for the online
leaderboard. Local scores cover Mini World only.

| Pillar | Tasks |
|---|---|
| Mind | M1 workpiece tracking, M2 memory cards |
| Act | DR1 conveyor picking, PR1 resistor adjustment |
| Mind2Act | CP02 cake decoration, CP05 keyboard sequence, CP06 weighing produce, CP10 ball return |

## Local setup

Use Chamber Framework 0.1.0 on a Linux NVIDIA host with Vulkan. Set
`WORLD_PYTHON` to an Isaac Sim 5.1 Python 3.11 launcher. Install the pinned
evaluator in that runtime or a dedicated overlay. Only evaluation assets are
needed. No HDF5 demonstrations or policy weights are used.

```sh
git clone https://github.com/Mind2Act-Benchmark/Mind2Act_World
git -C Mind2Act_World checkout ce6c471c55ccf180ebed2e6499d0cafff334b6ef
"$WORLD_PYTHON" -m pip install './Mind2Act_World[isaac]' pillow
export MIND2ACT_ASSETS="$PWD/mini-assets"
hf download Mind2Act-World/Mind2Act-Mini-Assets --repo-type dataset --local-dir "$MIND2ACT_ASSETS"
(cd "$MIND2ACT_ASSETS" && sha256sum -c SHA256SUMS && for f in archives/*.tar.zst; do tar --zstd -xf "$f"; done)
```

After accepting the Isaac Sim EULA, select a free physical GPU (5 below).
Keep CUDA visibility and Kit's renderer on that device. The official simulator
creates a portable Kit root under the worker's temporary directory.

```sh
export OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=5 CHAMBER_GPU_IDS=5
export MIND2ACT_KIT_ARGS="--/renderer/activeGpu=5"
chamber lint tasks/*
printf '%s\n' '{"workers":"1","sandbox":"local","sim_gpus":"5","max_turns":5}' > smoke.json
chamber run -p tasks/mind2act-pr1-easy --mode rl -c smoke.json --world-python "$WORLD_PYTHON" -a random -k 2
chamber run -p tasks/mind2act-pr1-easy --mode eval --env local --gpu-ids 5 --world-python "$WORLD_PYTHON" -a random -k 1
```

The reference Dockerfile takes named BuildKit contexts `upstream` (a clean
export of the pinned checkout with its full SHA in `SOURCE_COMMIT`) and
`assets` (extracted evaluation tree). Tag it `chamber-mind2act:1.0`.

## Interface

Use the episode instruction returned by reset. The three RGB views are
`cam_head`, `cam_left_wrist` and `cam_right_wrist`. Proprioception and targets
use 14 values, left then right, each with six absolute joint angles in radians
and one gripper opening clipped to [0,1]. Each 30 Hz action spans four 120 Hz
physics ticks. The task horizons follow the upstream E2E physics budgets.
The adapter passes native scene evidence to the task scorer, divides the
0–100 score by 100 and treats full credit as success. Chamber handles episode
scheduling and recording. Run `python generate_tasks.py` to regenerate task
files and print the registry entry.
