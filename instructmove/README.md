# InstructMove

This adapter runs the public [InstructMove benchmark](https://arxiv.org/html/2608.22990v1)
with RoboOrchardSim's evaluator, Isaac physics and native task validators.
Chamber supplies joint commands in place of an upstream policy server.

## Coverage

Each manifest represents 100 episodes at 30 Hz, with a 300-action limit.
Run `python generate_tasks.py` in this directory to regenerate the manifests.

| Task | Robot | Evaluation variants |
| --- | --- | --- |
| Category identification | PiperX | seen, unseen instance, unseen category |
| Attribute discrimination | PiperX | color, unseen instance |
| Spatial reasoning | Franka | seen, OOD, legacy |
| Pick and place | PiperX, Franka | unseen instance on each robot |

The [evaluation example](https://github.com/HorizonRobotics/RoboOrchardSim/blob/f2e041e5fabe354c1398ea97c934f603bb65d14d/examples/manipulation-app/configs/eval_example.yaml)
defines the semantic splits. The released shape example has a placeholder
path (`xxxxxx`). There is no separate material evaluation config. Both
embodiments are specified in `place_a2b_v1.yaml`.

Episode indices 0–99 select ascending candidate seeds from 100000. For
color, the evaluator skips seed 100049 because the asset resolver finds
no eligible distractor for `carrot_007`. Index 49 therefore uses 100050
and index 99 uses 100100. Spatial episodes follow the layout order and
seed in each released JSON plan. Seen and OOD refer to the
`spatial_pick_0708` plan names. The adapter preserves each layout's own
object split. The older `spatial_pick/sch/spatial_pick_eval.json` is
exposed separately as `legacy`. Its two-entry test plan repeats the first
two episodes. Keep legacy results separate when comparing newer schedules.

## Local world setup

1. Use [RoboOrchardSim at f2e041e](https://github.com/HorizonRobotics/RoboOrchardSim/tree/f2e041e5fabe354c1398ea97c934f603bb65d14d).
   Follow its local installation instructions including
   [cuRobo v0.7.6](https://github.com/NVlabs/curobo/tree/v0.7.6).
   Tested with Python 3.11, Isaac Sim 5.1.0, Isaac Lab 2.3.2, PyTorch
   2.7.0+cu128 and robo-orchard-core 0.4.0. The Chamber host can use a
   separate Python environment. Install `chamber-framework[open-rua]` there
   for Open-RUA. If using a source build of cuRobo, set `CUROBO_ROOT` to
   its checkout so local workers can import it from `src`.
2. Download the [instructmove_v1 asset tree at b50031f](https://huggingface.co/datasets/HorizonRobotics/robo_orchard_sim_assets/tree/b50031f92f04c0dec0d19590a8b178347c8a70bd)
   with LFS content. Keep its directory layout, including `configs`,
   `OBJECTS`, `BACKGROUND`, `PUBLIC_OBJECTS`, `ROBOTS` and `NVIDIA`.
   The v2 asset revision `542bec4` lacks the two
   `OBJECTS/splits/eval_split_v2/{dualarm,franka}_task_split.yaml` files.
3. The v1 tree omits the Franka USD used by the simulator. Copy
   [panda_instanceable.usd](https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.1/Isaac/IsaacLab/Robots/FrankaEmika/panda_instanceable.usd)
   and its dependencies from the same NVIDIA URL directory into
   `NVIDIA/Assets/Isaac/4.1/Isaac/IsaacLab/Robots/FrankaEmika/` under
   the asset root. Preserve relative paths for `Materials/Materials.usd`,
   `Props/panda_link0.usd` through `Props/panda_link7.usd`, and
   `Props/{panda_hand,panda_leftfinger,panda_rightfinger,instanceable_collision_meshes}.usd`.

Run from this directory with a single GPU assigned to the worker.
The image name in the manifests is a local tag. The verified path uses
the local backend and a separate simulator interpreter.

```sh
export INSTRUCTMOVE_ROOT=/path/to/RoboOrchardSim
export ORCHARD_ASSET=/path/to/robo_orchard_sim_assets
export WORLD_PYTHON=/path/to/simulator/venv/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=7 CHAMBER_GPU_IDS=7 CHAMBER_GPU_INDEX=7
chamber lint tasks/*
config=$(mktemp --suffix=.json)
printf '%s\n' '{"workers":"1","sandbox":"local","sim_gpus":"7","max_turns":3}' > "$config"
chamber run --mode rl --env local -c "$config" --world-python "$WORLD_PYTHON" \
  -p tasks/instructmove-place-a2b-franka-unseen-instance -a random -k 2
```

On hosts with multiple Vulkan ICDs, select the NVIDIA ICD using
`VK_DRIVER_FILES` and `VK_ICD_FILENAMES` so Kit's physical adapter
indices match the GPU assignment. `INSTRUCTMOVE_KIT_ARGS` accepts
additional Kit flags such as `--ext-folder /path/to/offline/extensions`.
Kit defaults to a worker-local portable root. Give concurrent workers
separate writable cache directories.

## Observation, control and grading

Three synchronized 1280×720 RGB-D views expose image-plane depth in
metres as float32, with invalid samples set to zero. Intrinsics are in
pixels. Extrinsics map OpenCV camera coordinates into environment-local
world coordinates. End-effector poses use xyz and scalar-first wxyz.
Actions are absolute joint targets in radians followed by gripper width
in metres for each arm, left then right on PiperX (14 values) or one arm
on Franka (8 values). A skipped render still advances physics and the
validator. The next snapshot or render refreshes all cameras once.

The trusted grade returns the native validator's progress as both raw
score and reward, plus its independent binary success flag. The pinned
[validator definitions](https://github.com/HorizonRobotics/RoboOrchardSim/tree/f2e041e5fabe354c1398ea97c934f603bb65d14d/robo_orchard_sim/orchard_env/task_templates)
track reach, contact, grasp and lift, plus reaching the destination and
placing/releasing for pick and place. These are finer stages than the
paper's Table 2 summary. Agent observations omit grading and object poses.

## Verification and compatibility

- All 900 episode configs built with the native resolver and converted
  to Isaac configs. Episode zero of each variant ran a physical step.
- Across PiperX category and Franka placement, 27 table points from the
  simulator's USD geometry gave a maximum back-projection error of 1.101 mm
  on the three fixed cameras. Wrist views were checked for
  aligned, finite RGB-D, without a separate geometric error bound.
- Both bridge probes executed three Open-RUA actions and a two-step chunk
  with no rejections. A two-episode RL smoke test reused one worker.
  Harbor validated the eval ATIF-v1.6 export. These tests check the
  interface and execution path. The random policy did not solve the tasks.
- The adapter temporarily binds the Isaac reset event type during spatial
  environment creation because Core 0.4 checks exact class identity.
  Camera references are released before stage reuse. Kit may log two
  static-body joint errors on the background room door during startup.
  These did not prevent the manipulation tasks from running.
