"""Run from the Hub root with an idle GPU index: python tests/geniesim_oci.py 0."""

import asyncio
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from chamber.rollout.adapters.task import native_worker_launch
from chamber.rollout.protocol import RolloutError
from chamber.rollout.wire import SubprocessWorldWorker

TASKS = Path(__file__).resolve().parents[1] / "geniesim/tasks"


def check_views(obs, dof):
    assert len(obs["proprio"]) == dof and np.isfinite(obs["proprio"]).all()
    summary = {}
    for side in ("left", "right"):
        arm = obs["robot_state"]["arms"][side]
        assert len(arm["joint_positions"]) == 7 and len(arm["gripper_position"]) == 20
        assert np.isfinite(arm["joint_positions"]).all()
        assert np.isfinite(arm["gripper_position"]).all()
        assert len(arm["ee_pose"]) == 7 and np.isfinite(arm["ee_pose"]).all()
        np.testing.assert_allclose(np.linalg.norm(arm["ee_pose"][3:]), 1, atol=1e-5)
    for name in ("head", "left_hand", "right_hand"):
        rgb, depth, meta = obs[name], obs["depths"][name], obs["cameras_meta"][name]
        assert rgb.shape == (meta["height"], meta["width"], 3)
        assert rgb.dtype == np.uint8 and np.ptp(rgb) > 0
        assert depth.shape == rgb.shape[:2] and depth.dtype == np.float32
        assert np.isfinite(depth).all() and depth.min() >= 0 and depth.max() > 0
        k, pose = np.asarray(meta["intrinsics"]), np.asarray(meta["extrinsics"])
        assert k.shape == (3, 3) and k[0, 0] > 0 and k[1, 1] > 0
        assert pose.shape == (4, 4) and np.isfinite(pose).all()
        np.testing.assert_allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
        np.testing.assert_allclose(np.linalg.det(pose[:3, :3]), 1, atol=1e-5)
        summary[name] = (rgb.shape, round(float(np.mean(depth > 0)), 3))
    return summary


async def smoke(path, gpu, logs):
    launch = native_worker_launch(path, sandbox="oci", unshare_net=True, gpus=1)
    cmd = [
        s.replace("{gpu}", gpu).replace("{worker_id}", path.name)
        for s in launch.command
    ]
    worker = SubprocessWorldWorker(
        path.name,
        cmd,
        reset_timeout_s=900,
        call_timeout_s=180,
        log_path=logs / (path.name + ".log"),
    )
    start = time.monotonic()
    try:
        await worker.start()
        obs = await worker.reset(seed=0)
        dof = 62 if path.name.endswith("_stack_bowls") else 54
        before = check_views(obs, dof)
        step = await worker.step_chunk([obs["proprio"]] * 2)
        assert step.applied_steps == 2
        after = check_views(step.observation, dof)
        for name in before:
            assert not np.array_equal(obs[name], step.observation[name]), name
            assert not np.array_equal(
                obs["depths"][name], step.observation["depths"][name]
            ), name
        result = await worker.verify()
        assert 0 <= result.reward <= 1 and 0 <= result.breakdown["raw_score"] <= 1
        repeated = check_views(await worker.reset(seed=1), dof)
    finally:
        await worker.close()
    print(
        path.name,
        before,
        after,
        repeated,
        step.reward,
        result,
        round(time.monotonic() - start, 2),
        flush=True,
    )


def main(gpu):
    logs = Path(tempfile.mkdtemp(prefix="geniesim-smoke-"))
    print("Worker logs", logs, flush=True)
    errors = []
    for task in (
        "wok_flip",
        "rubik_cube_solve",
        "cloth_hanger",
        "drawstring_bag",
        "fold_cloth",
        "stack_bowls",
    ):
        path = TASKS / f"g2crsbwuji_dexmanip_{task}"
        if subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                gpu,
                "--query-compute-apps=pid",
                "--format=csv,noheader",
            ],
            timeout=10,
        ).strip():
            raise RuntimeError(f"GPU {gpu} already has compute jobs")
        try:
            asyncio.run(smoke(path, gpu, logs))
        except (AssertionError, RolloutError, OSError, ValueError, KeyError) as exc:
            print(f"{path.name} failed: {exc!r}", file=sys.stderr, flush=True)
            exc.add_note(path.name)
            errors.append(exc)
    if errors:
        raise ExceptionGroup("Genie Sim smoke failures", errors)


if __name__ == "__main__":
    main(str(int(sys.argv[1])))
