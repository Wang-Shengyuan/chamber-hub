"""Opt-in EGL probe. Run in the world interpreter with Chamber and adapter on PYTHONPATH."""

import asyncio
import io
import tempfile
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
from adapter import AXES, CAMERAS, make_world
from chamber.rollout.adapters.worker import AdapterHandler
from chamber.rollout.chamber_session import connect, decode_png
from chamber.rollout.harnesses.open_rua import _Controller
from chamber.rollout.protocol import StepResult
from chamber.rollout.session_bridge import WarmWorldBridge, agent_options
from PIL import Image


class ProbeWorker(AdapterHandler):
    """Keep MuJoCo local to the verifier while exercising the real HTTP client."""

    async def step(self, action):
        return StepResult(**super().step_chunk([action]))

    async def step_chunk(self, actions):
        return StepResult(**super().step_chunk(actions))


def public(reply):
    if isinstance(reply, dict):
        assert not reply.keys() & {
            "success",
            "reward",
            "state",
            "object_poses",
            "objects",
            "task_id",
            "category",
            "axis",
            "suite",
            "difficulty_level",
            "init_state_idx",
            "seed",
        }
        for value in reply.values():
            public(value)
    elif isinstance(reply, list):
        for value in reply:
            public(value)


def exercise(bridge):
    client = connect(bridge.url, bridge.token)
    controller = _Controller(client)
    public(controller.state)
    for _ in range(3):
        pose = controller.measured("arm")["ee_pose"]
        target = SimpleNamespace(
            position=np.array(pose[:3]) + [0.003, 0, 0], quaternion=pose[3:]
        )
        controller.advance({"arm": SimpleNamespace(pose=target, gripper=1.0)})
        public(controller.state)
    public(client.step_chunk([[0] * 6 + [-1]] * 2))
    snapshot = client.snapshot()
    public(snapshot)
    images = client.render(inline=False)
    public(images)
    assert all(img["snapshot_id"] == snapshot["snapshot_id"] for img in images)
    result = client.submit()
    public(result)
    assert result["submitted_steps"] == 5
    return snapshot, images


def ray_errors(sim, name, depth, meta):
    """Compare pixel centres on smooth surfaces to independent MuJoCo visual rays."""
    model, data = sim.model._model, sim.data._data
    groups = sim._render_context_offscreen.vopt.geomgroup
    camera = sim.model.camera_name2id(CAMERAS[name])
    origin = data.cam_xpos[camera]
    rotation = data.cam_xmat[camera].reshape(3, 3)
    h, w = depth.shape
    f = h / (2 * np.tan(np.radians(model.cam_fovy[camera]) / 2))
    k_inv = np.linalg.inv(meta["intrinsics"])
    pose = np.asarray(meta["extrinsics"])
    assert meta["axes"] == "opencv" and meta["convention"] == "cam_to_world"
    assert depth.dtype == np.float32 and (w, h) == (meta["width"], meta["height"])
    errors = []
    for y in range(12, h - 12, 16):
        for x in range(12, w - 12, 16):
            # Exclude silhouettes, far clipping and near-plane cutaways.
            if (
                np.ptp(depth[y - 1 : y + 2, x - 1 : x + 2]) > 0.025
                or not 0.04 < depth[y, x] < 2
            ):
                continue
            direction = rotation @ [x + 0.5 - w / 2, h / 2 - y - 0.5, -f]
            direction /= np.linalg.norm(direction)
            distance = mujoco.mj_ray(
                model, data, origin, direction, groups, 1, -1, np.empty(1, np.int32)
            )
            if distance <= 0:
                continue
            point = k_inv @ [x + 0.5, y + 0.5, 1] * depth[y, x]
            predicted = pose[:3, :3] @ point + pose[:3, 3]
            errors.append(np.linalg.norm(predicted - (origin + direction * distance)))
    assert len(errors) >= 10
    return errors


async def probe(axis):
    world = make_world("libero_spatial", axis)
    worker = ProbeWorker(world, max_steps=300, cameras=list(CAMERAS))
    seed = 5 if axis == "camera" else 0
    try:
        obs = worker.reset(seed, agent_options())
        assert obs["info"]["category"] == AXES[axis]
        assert obs["instruction"] == world.env.language_instruction
        with tempfile.TemporaryDirectory() as workspace:
            async with WarmWorldBridge(
                worker, seed=seed, observation=obs, workspace=Path(workspace)
            ) as bridge:
                snapshot, images = await asyncio.to_thread(exercise, bridge)
            await bridge.ensure_submitted_state()
        assert bridge.stats.rejected_actions == 0 and bridge.stats.sim_steps == 5
        grade = worker.verify()
        assert grade["breakdown"]["steps"] == 5
        assert (
            grade["reward"]
            == float(world.env.check_success())
            == float(grade["success"])
        )
        errors = []
        assert {frame["camera"] for frame in images} == set(CAMERAS)
        for frame in images:
            name = frame["camera"]
            image = np.asarray(
                Image.open(io.BytesIO(decode_png(frame["data_url"]))).convert("RGB")
            )
            np.testing.assert_array_equal(image, world.render()[name])
            errors.extend(
                ray_errors(
                    world.sim_env.sim,
                    name,
                    snapshot["depths"][name],
                    snapshot["cameras_meta"][name],
                )
            )
        print(
            f"{axis}: {len(errors)} rays, max {max(errors) * 1000:.3f} mm, {bridge.stats.sim_steps} steps, {bridge.stats.rejected_actions} rejected, grade {grade['reward']}",
            flush=True,
        )
        assert max(errors) < 0.020
    finally:
        worker.close()


def check_lazy_noise():
    """A periodic seed and the same action must reproduce both RGB-D frames."""
    world = make_world("libero_object", "noise")
    action = [0.1, 0, 0, 0, 0, 0, -1]
    try:
        world.reset(0)
        direct = world.step(action)[0]
        world.reset(len(world.variants))
        skipped = world.step(action, render=False)[0]
        assert "images" not in skipped and "depths" not in skipped
        lazy = world.render_snapshot()
        for name in CAMERAS:
            for key in ("images", "depths"):
                np.testing.assert_array_equal(direct[key][name], lazy[key][name])
        print("Noise replay matched both RGB-D frames exactly.")
    finally:
        world.close()


async def main():
    for axis in AXES:
        await probe(axis)
    check_lazy_noise()


if __name__ == "__main__":
    asyncio.run(main())
