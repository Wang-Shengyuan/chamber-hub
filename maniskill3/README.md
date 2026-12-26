# ManiSkill 3.0.1

`maniskill3@1.0` exposes 44 registered environments through Chamber's built-in
Gymnasium adapter. The original 33 use bundled assets. DrawSVG adds
`svgpathtools==1.7.1` (included in the [worker image](Dockerfile)). Ten tasks
use external data. The [generator](generate_tasks.py) lists all instructions
and upstream time limits. Run `python3 maniskill3/generate_tasks.py` from the hub root.

## Setup

Use the same exported variables for downloads and the local Chamber host.
ManiSkill appends `data/` to the asset root. For containers mount that root
at the same path and pass the environment variable into the worker.

```sh
export MS_ASSET_DIR=/dev/shm/chamber/maniskill_assets TMPDIR=/dev/shm/chamber/tmp HF_HOME=/dev/shm/chamber/hf_cache PYTHONDONTWRITEBYTECODE=1
mkdir -p "$MS_ASSET_DIR" "$TMPDIR" "$HF_HOME"
for id in ycb widowxai widowx250s bridge_v2_real2sim oakink-v2 pick_clutter_ycb_configs; do python -m mani_skill.utils.download_asset "$id" -y || break; done
```

Use a fresh destination. The upstream `-y` option replaces existing data.
If UCSD is offline, extract `maniskill_ycb/pick_clutter/ycb_train_5k.json.gz`
from the [CenterGrasp backup](https://centergrasp.cs.uni-freiburg.de/download/maniskill_ycb.tar.gz)
into `$MS_ASSET_DIR/data/tasks/pick_clutter/`. Verify the file against the
upstream SHA-256 `70ec176c7036f326ea7813b77f8c03bea9db5960198498957a49b2895a9ec338`.

Follow the [local run instructions](../README.md#maniskill3-quickstart).
Scalar workers use CPU physics and GPU RGB rendering. For 2–8 environments
the Gymnasium adapter passes `num_envs` directly and selects GPU physics.
The incremental VRAM setting is a planning estimate. Live checks covered
PickCube at widths 1, 2, 4 and 8. The zero-action success flags agreed,
but identical seeds produced different dense returns across rows. The native
initializer seeds batched torch random draws from the first seed. Do not
assume identical trajectories across widths or independent row replay. The four Bridge scenes use
`rgb+segmentation` and expose RGB at `sensor_data/3rd_view_camera/rgb`.
Other tasks use state observations and the rendered `agentview`.

**Scoring limit.** PickClutterYCB supports interaction, but 3.0.1's
`PickClutterEnv.evaluate()` always returns false for both success and failure.
Exclude it from success-rate comparisons. No substitute reward is used.

## Registry audit

The 44 task files and 30 exclusions below account for all 74 registrations.
Every name below carries the suffix `-v1`.

| Count | Excluded environments | Reason |
| ---: | --- | --- |
| 9 | MS-CartpoleBalance, MS-CartpoleSwingUp, MS-HopperStand, MS-HopperHop, MS-HumanoidStand, MS-HumanoidWalk, MS-HumanoidRun, MS-AntWalk, MS-AntRun | Balance and locomotion benchmarks without object manipulation |
| 5 | AnymalC-Reach, AnymalC-Spin, UnitreeGo2-Reach, UnitreeH1Stand, UnitreeG1Stand | Robot navigation, rotation or standing |
| 3 | Empty, SceneManipulation, TableTopFreeDraw | Empty world, scene template or free drawing. Each returns an empty evaluation |
| 8 | ArchitecTHOR_SceneManipulation, ReplicaCAD_SceneManipulation, ReplicaCADPrepareGroceriesTrain_SceneManipulation, ReplicaCADPrepareGroceriesVal_SceneManipulation, ReplicaCADSetTableTrain_SceneManipulation, ReplicaCADSetTableVal_SceneManipulation, ReplicaCADTidyHouseTrain_SceneManipulation, ReplicaCADTidyHouseVal_SceneManipulation | All register the same SceneManipulationEnv class. Its evaluate() returns an empty dictionary and provides no success signal |
| 1 | RoboCasaKitchen | Kitchen scene builder. Its evaluate() also returns an empty dictionary |
| 3 | OpenCabinetDoor, OpenCabinetDrawer, TurnFaucet | [Processed PartNet assets unavailable](https://github.com/mani-skill/ManiSkill/issues/1489). curl (28) connecting to storage1.ucsd.edu:443 for partnet_mobility/dataset/1000.zip. Raw PartNet lacks the processed mobility_cvx.urdf |
| 1 | AssemblingKits | curl (28) connecting to storage1.ucsd.edu:443 for assembling_kits_v1.zip |
