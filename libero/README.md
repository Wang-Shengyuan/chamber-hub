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
  gym==0.25.2 bddl==1.0.1 easydict==1.15 matplotlib==3.10.3 \
  opencv-python==4.11.0.86 cloudpickle==3.1.1 PyYAML==6.0.2
site=$("$WORLD_PYTHON" -c 'import site; print(site.getsitepackages()[0])')
printf '%s\n' "$PWD/LIBERO" > "$site/libero.pth"
export MUJOCO_GL=egl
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

To regenerate tasks in a Hub clone, run `"$WORLD_PYTHON" libero/generate_tasks.py`
and then `chamber datasets registry` from its root. The five suite views link
to canonical directories under `tasks/` and share [adapter.py](adapter.py).
