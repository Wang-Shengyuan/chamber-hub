# LIBERO

Use a Linux host with a free NVIDIA GPU, EGL, GL, GLFW, GLib and OpenMP.
The simulator needs the [pinned upstream LIBERO source](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01)
including its assets, BDDL files and initial states. Demonstration downloads
are unnecessary. The [Dockerfile](Dockerfile) lists the system packages and
provides an alternative worker image.

## Local simulator

Run in a fresh directory outside the Hub. Install Chamber separately using
the [quickstart](../README.md#zero-clone-usage-vs-local-clone).

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
git -C LIBERO checkout --detach 8f1084e3132a39270c3a13ebe37270a43ece2a01
python3.12 -m venv libero-env
export WORLD_PYTHON="$PWD/libero-env/bin/python"
"$WORLD_PYTHON" -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
"$WORLD_PYTHON" -m pip install numpy==1.26.4 mujoco==3.2.6 robosuite==1.4.0 \
  gym==0.25.2 bddl==1.0.1 termcolor==3.4.0 future==1.0.0 easydict==1.15 matplotlib==3.10.3 \
  opencv-python==4.11.0.86 cloudpickle==3.1.1 PyYAML==6.0.2
site=$("$WORLD_PYTHON" -c 'import site; print(site.getsitepackages()[0])')
printf '%s\n' "$PWD/LIBERO" > "$site/libero.pth"
export MUJOCO_GL=egl
"$WORLD_PYTHON" -c 'import robosuite, bddl.parsing'
chamber run -d libero-spatial@1.0 -t libero-spatial-0 --mode eval --env local \
  --world-python "$WORLD_PYTHON" -a random -k 2
```

Omit `-t` for all ten spatial tasks. Use `-d libero@1.0` for all 130 tasks.
For warm rollouts use `--mode rl --sandbox local --workers 1` in place of
`--mode eval --env local`.

## Interface and grading

Task IDs start at zero. The seed selects one of 50 initial states modulo 50,
followed by ten settling steps. Observations include agent and wrist cameras,
end-effector pose and gripper joints. Each action contains seven values in
`[-1, 1]` for translation, rotation and gripper (-1 opens, +1 closes).
The binary grade comes from the simulator's `check_success()`.
Episodes end after 220 (spatial), 280 (object), 300 (goal), 520 (10) or 400 (90)
actions, the limits of the OpenVLA evaluation. Settling steps are not counted.

## Interactive resets and commands

With a running scalar Chamber pool, choose an initial state independently of
the episode seed. Camera frames arrive as arrays without Base64 encoding.

```python
from chamber.rollout import RolloutRequest

request = RolloutRequest(task_dir, seed=42, reset_options={"init_state_idx": 7})
async with pool.lease_session(request) as env:
    result = await env.step(policy(env.initial_observation))
    verdict = await env.verify()
```

Set `allowed_init_range = [lo, hi]` in `adapter_kwargs` to restrict the state
bank. Both endpoints are inclusive. Reset options may narrow this range.
Out-of-range indices fail before simulation, including seed-derived indices.

The adapter defaults to RGB and depth, with principal point `(w/2, h/2)`.
Set `camera_depths = false` for RGB only or `principal_point = "pixel_center"`
for `((w-1)/2, (h-1)/2)`. Images are flipped vertically from OpenGL. Left and
right and the original instruction stay unchanged.

By default, success ends the episode and grading adds no ticks. Set
`stop_on_success = false` to continue past transient success, leaving the
worker's early-stop flag off. With `terminal_hold_steps = N`, grading applies
up to N extra ticks once, then caches the final verdict. These ticks count
toward the grade's `steps`. The default `hold_action()` returns seven zeros.
Robosuite 1.4.0 PandaGripper integrates the sign of the command, so a zero
holds the current gripper target while the pose delta stays zero. Subclasses
can override `hold_action()` for other controllers.

For structured actions, add a subclass in your own adapter file and point
the task's `adapter` at `MyLiberoWorld`. Each yielded vector costs one tick.

```python
class MyLiberoWorld(LiberoWorld):
    def action_space_info(self):
        return {"observation_spec": super().action_space_info()["observation_spec"]}

    def commands(self, action):
        yield from action["deltas"]
```

Check a stock task from the Hub root using independent cold and warm workers.

```bash
printf '%s\n' '[[0,0,0,0,0,0,-1],[0,0,0,0,0,0,-1]]' > actions.json
chamber verify-warm-reset libero/tasks/spatial/libero-spatial-0 \
  --sandbox local --world-python "$WORLD_PYTHON" --actions actions.json \
  --reset-options '{"init_state_idx":7}' --other-init-state-idx 9
```

## Evaluation

Use `--tag leaderboard_40 --all-episodes` with the full dataset. The
[OpenVLA evaluation loop](https://github.com/openvla/openvla/blob/main/experiments/robot/libero/run_libero_eval.py)
allows 220 policy steps for Spatial, 280 for Object, 300 for Goal, 520 for
LIBERO-10 and 400 for LIBERO-90. Reset performs ten settling steps before
the action budget starts. The main score weights the first four suite
success rates equally. LIBERO-90 is reported separately.

## Regenerating tasks

To regenerate tasks in a Hub clone, run `"$WORLD_PYTHON" libero/generate_tasks.py`
and then `chamber datasets registry` from its root. The five suite views link
to canonical directories under `tasks/` and share [adapter.py](adapter.py).
