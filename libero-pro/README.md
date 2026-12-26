# LIBERO-Pro

Native Chamber worlds for [Zhou et al., LIBERO-Pro](https://arxiv.org/abs/2510.03827).
Use the [upstream robustness branch at 2b910b5](https://github.com/Zxy-MLlab/LIBERO-PRO/tree/2b910b5b5f53016bef9907632f6f840f1ce2229c)
and [published data at c86fc3b](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro/tree/c86fc3b8293185a6f373677018ff3e37f8391602).
This commit includes the master evaluation code plus the parser and simulation hooks
required for the seven extra cases. Master alone ignores those BDDL fields.

## Setup

Use a dedicated simulator Python with the upstream LIBERO dependencies. Tested with
Python 3.12, NumPy 1.26.4, MuJoCo 3.2.6, robosuite 1.4.0, gym 0.25.2,
bddl 1.0.1, torch 2.5.1 CPU, OpenCV, matplotlib, PyYAML, cloudpickle and easydict.
Keep simulator code and assets outside the hub. Use only trusted archives because
upstream stores NumPy states in pickled torch files.

```sh
git clone https://github.com/Zxy-MLlab/LIBERO-PRO.git "$PRO_ROOT"
git -C "$PRO_ROOT" checkout --detach 2b910b5b5f53016bef9907632f6f840f1ce2229c
hf download zhouxueyang/LIBERO-Pro --repo-type dataset \
  --revision c86fc3b8293185a6f373677018ff3e37f8391602 --local-dir "$LIBERO_PRO_DATA"
export PRO_ROOT LIBERO_PRO_DATA MUJOCO_GL=egl
```

Set `PRO_ROOT` and `LIBERO_PRO_DATA` to separate absolute paths before setup.
For local workers, Chamber prepends `PRO_ROOT` to the simulator's `PYTHONPATH`.
Pass the simulator interpreter as `--world-python`. From this directory,
a two-episode smoke run is

```sh
chamber run -p tasks/libero_spatial/spatial-swap-0 --mode rl -k 2 \
  --sandbox local --world-python "$WORLD_PYTHON" --gpu-ids "$GPU" --workers 1
```

Run `PYTHONPATH="$PRO_ROOT" python generate_tasks.py` in the simulator environment to regenerate the
manifests. The generator reads BDDL instructions, including changed objectives and
paraphrases, and never edits the registry. The suite tag is one of
`libero_spatial`, `libero_object`, `libero_goal`, `libero_10`. Their action limits
are respectively 220, 280, 300 and 520. Upstream defines no Pro evaluation for
LIBERO-90.

## Evaluation slices

Each task has 50 episodes indexed 0–49. The 1,059 tasks comprise

| Tag | Tasks | Selection |
| --- | ---: | --- |
| single | 200 | Four suites × ten tasks × object, swap, language, task, environment |
| combined | 440 | All 11 subsets of two or more of swap, environment, object and language. Task changes are exclusive. |
| position | 99 | Object suite X/Y offsets 0.1 through 0.5, tagged e.g. `x0.1` |
| robustness | 320 | Clean baseline plus visual noise, camera angle, runtime motion, texture, occlusion, shape and initial pose |

After hub registration, select a single cell with e.g.
`chamber run -d libero-pro --tag single --tag object --tag libero_goal -k 50`
plus the worker flags above. For a four-axis score, run `single` separately for
`object`, `swap`, `task` and `environment`, averaging the four per-axis success
rates equally. Use `language` for semantic paraphrases. The upstream leaderboard
reports **five** separate axes including both task and language. The four sets
with published perturbed state archives are object, swap, task and language.
Always report the selected axes. Exclude combinations, sweeps and the robustness
extension from single-axis scores.

## Fidelity and limits

- The four published sets use their own BDDL and initial states. The position
  sweep uses the matching upstream folders directly. The y0.5 cream-cheese
  archive has zero states and is omitted. No synthetic episodes replace it.
- Environment and custom combinations use the upstream combined perturbator
  with seed 28, including the global swap RNG. The upstream environment stage
  always selects the living room table, which can leave a scene unchanged.
  As in the official initialization script, each episode takes a fresh simulator
  constructor state before reset. We generate it on demand with the episode
  index as RNG seed. These are reproducible choices for unpublished states.
- Two upstream generator defects require temporary corrections for combinations.
  The unnamed cabinet key in `ood_object.yaml` is filled from the source fixture
  type. Scene 5's double-prefixed mug type is grouped with the other white
  porcelain mug while preserving distinct IDs. Published BDDLs are unchanged.
- Robustness cases share original states. Occlusion inserts the extra book joint
  at its model addresses before upstream placement and pinning. The simulator
  applies static changes and near-grasp motion with the configured fallback.
  RGB noise uses episode index plus step. Both cameras expose aligned metric
  depth and OpenCV camera-to-world poses. Ten open-gripper settling steps are
  excluded from the action limit. Only upstream `check_success()` grades a run.
