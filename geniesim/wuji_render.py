"""Render rectified RGB and axial depth from one frozen native state in Kit."""

import os
import sys
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np
from adapter import _pose, _transform

NAMES = {"head": "head", "hand_left": "left_hand", "hand_right": "right_hand"}


def _world(stage, path, matrix):
    from pxr import Gf, UsdGeom

    xform = UsdGeom.Xformable(stage.GetPrimAtPath(path))
    if not xform:
        raise ValueError(f"Missing transform for {path}")
    op = next(
        (
            op
            for op in xform.GetOrderedXformOps()
            if op.GetOpName() == "xformOp:transform:chamber"
        ),
        None,
    )
    if op is None:
        op = xform.AddTransformOp(UsdGeom.XformOp.PrecisionDouble, "chamber")
        xform.SetXformOpOrder([op], resetXformStack=True)
    op.Set(Gf.Matrix4d(matrix.T.tolist()))


def _robot_tree(stage):
    from geniesim_benchmark.backends.mujoco.rubik.robot_render import (
        RobotPoseTree,
        joint_frame,
    )
    from pxr import UsdPhysics

    joints = []
    for prim in list(stage.Traverse()):
        if not prim.IsA(UsdPhysics.Joint) or not str(prim.GetPath()).startswith(
            "/genie/"
        ):
            continue
        joint = {
            "name": prim.GetName(),
            "kind": prim.GetTypeName(),
            "axis": prim.GetAttribute("physics:axis").Get(),
        }
        for i, link in enumerate(("parent", "child")):
            target = prim.GetRelationship(f"physics:body{i}").GetTargets()
            joint[link] = str(target[0]) if target else ""
            q = prim.GetAttribute(f"physics:localRot{i}").Get()
            xyz = prim.GetAttribute(f"physics:localPos{i}").Get()
            joint[f"frame{i}"] = joint_frame(xyz, [q.GetReal(), *q.GetImaginary()])
        joints.append(joint)
        prim.SetActive(False)
    return RobotPoseTree(joints)


def _open(stage, frame):
    from pxr import UsdGeom

    if frame["engine"] == "newton":
        from _isaac_snapshot_scene import SnapshotScene

        return SnapshotScene(stage)
    robot = UsdGeom.Xform.Define(stage, "/genie")
    if frame["engine"] == "mujoco":
        from geniesim_benchmark.hdr_background import apply_hdr

        scene = frame["scene"]
        robot.GetPrim().GetReferences().AddReference(scene["robot_usd"])
        apply_hdr(stage, scene["hdr_background"])
        return _robot_tree(stage)
    from _material_generalization import apply_material_plan

    robot.GetPrim().GetReferences().AddReference(frame["robot"])
    material = frame["material"]
    apply_material_plan(stage, material["episode_plan"], material["receipt_path"])


def _camera_pose(camera):
    z = np.array(camera["forward"], dtype=float)
    z /= np.linalg.norm(z)
    x = np.cross(z, camera["up"])
    x /= np.linalg.norm(x)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((x, np.cross(z, x), z))
    pose[:3, 3] = camera["eye"]
    return pose


def _cloth(stage, frame):
    from _isaac_render_common import _DEFORMABLE_SCHEMAS
    from pxr import UsdGeom, Vt

    snap = frame["snapshot"]
    bodies = {}
    for path, raw in snap["bodies"].items():
        name = path.rsplit("/", 1)[-1]
        m = bodies[name] = _transform(raw[:3], raw[3:])
        _world(stage, "/genie/" + name if path.startswith("/genie/") else path, m)
    for entry in snap["deformables"]:
        mesh = UsdGeom.Mesh.Get(stage, entry["prim_path"])
        points = np.asarray(entry["points"], dtype=np.float32)
        if len(mesh.GetPointsAttr().Get()) != len(points):
            raise ValueError("Deformable topology differs from the authored mesh")
        prim = mesh.GetPrim()
        for schema in set(prim.GetAppliedSchemas()).intersection(_DEFORMABLE_SCHEMAS):
            prim.RemoveAppliedSchema(schema)
        UsdGeom.Xformable(mesh).SetXformOpOrder([], resetXformStack=True)
        mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
        mesh.CreateExtentAttr().Set(
            Vt.Vec3fArray.FromNumpy(np.stack([points.min(0), points.max(0)]))
        )
    cameras = {}
    for name, c in zip(NAMES, frame["cameras"], strict=True):
        pose = bodies[c["frame_id"]] @ _transform(**c["extrinsic"])
        cameras[name] = dict(
            **c["sensor"],
            intrinsics=c["intrinsic"],
            pose=pose @ np.diag([1, -1, -1, 1]),
        )
    return cameras, bodies


def _apply(stage, scene, frame):
    if frame["engine"] == "mujoco":
        for path, m in scene.evaluate(frame["angles"], frame["base"]).items():
            _world(stage, path, m)
        for name, m in frame["cubes"].items():
            path = "/World/objects/rubik_cube"
            _world(stage, path if name == "cube_middle" else path + "/" + name, m)
        return frame["cameras"], [frame["base"], *frame["ends"]]
    if frame["engine"] == "newton":
        scene.apply(frame["scene"])
        bodies = {
            k: _transform(v[:3], np.roll(v[3:], 1))
            for k, v in frame["scene"]["body_poses"].items()
        }
        cameras = frame["cameras"]
    else:
        cameras, bodies = _cloth(stage, frame)
    links = []
    for name in ("base_link", "arm_l_end_link", "arm_r_end_link"):
        binding = frame["bindings"]["frames"][name]
        links.append(bodies[binding["body_name"]] @ binding["body_from_frame"])
    return cameras, links


def _camera(stage, name, c):
    from geniesim_benchmark.backends.mujoco.rubik.cameras import projection_parameters
    from pxr import Gf, UsdGeom

    width, height = c["width"], c["height"]
    intr = {k: c["intrinsics"][k] for k in ("fx", "fy", "cx", "cy")}
    p = projection_parameters({"width": width, "height": height, "intrinsics": intr})
    path = "/World/Chamber/" + name
    camera = UsdGeom.Camera.Define(stage, path)
    camera.CreateFocalLengthAttr(p["focal"])
    camera.CreateHorizontalApertureAttr(p["horizontal"])
    camera.CreateVerticalApertureAttr(p["vertical"])
    camera.CreateHorizontalApertureOffsetAttr(p["horizontal_offset"])
    camera.CreateVerticalApertureOffsetAttr(p["vertical_offset"])
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 1000.0))
    pose = c["pose"] if "pose" in c else _camera_pose(c)
    _world(stage, path, pose @ np.diag([1, -1, -1, 1]))
    k = [[intr["fx"], 0, intr["cx"]], [0, intr["fy"], intr["cy"]], [0, 0, 1.0]]
    return path, {
        "width": width,
        "height": height,
        "intrinsics": k,
        "extrinsics": pose.tolist(),
        "convention": "cam_to_world",
        "axes": "opencv",
    }


def serve(pipe, app):
    import carb
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd

    settings = carb.settings.get_settings()
    settings.set("/rtx/dataWindow/fitOutputToDataWindow", True)
    settings.set("/rtx/post/motionblur/enabled", False)
    omni.timeline.get_timeline_interface().stop()
    context = omni.usd.get_context()
    products = {}
    while True:
        try:
            frame = pipe.recv()
        except EOFError:
            return
        first = not products
        if first:
            if frame["engine"] == "newton":
                context.new_stage()
            else:
                source = frame["scene"]
                if not context.open_stage(
                    source if isinstance(source, str) else source["scene_usda"]
                ):
                    raise RuntimeError("Failed to open Wuji render scene")
            stage = context.get_stage()
            stage.SetEditTarget(stage.GetSessionLayer())
            scene = _open(stage, frame)
        views, poses = _apply(stage, scene, frame)
        metadata = {}
        for key, name in NAMES.items():
            path, meta = _camera(stage, name, views[key])
            metadata[name] = meta
            if first:
                product = rep.create.render_product(
                    path, (meta["width"], meta["height"]), force_new=True
                )
                rgb, depth = [
                    rep.AnnotatorRegistry.get_annotator(k)
                    for k in ("rgb", "distance_to_image_plane")
                ]
                rgb.attach(product)
                depth.attach(product)
                products[name] = product, rgb, depth
        if first:
            for _ in range(20):
                app.update()
        rep.orchestrator.step(
            rt_subframes=2, pause_timeline=True, delta_time=0.0, wait_for_render=True
        )
        images, depths = {}, {}
        for name, (_, rgb, depth) in products.items():
            color = rgb.get_data(device="cpu", do_array_copy=True)
            z = depth.get_data(device="cpu", do_array_copy=True)
            shape = metadata[name]["height"], metadata[name]["width"]
            if color.shape[:2] != shape or color.dtype != np.uint8 or z.shape != shape:
                raise RuntimeError(
                    f"Invalid RTX frame for {name}: {color.shape}, {z.shape}"
                )
            images[name] = np.ascontiguousarray(color[:, :, :3])
            depths[name] = np.where(np.isfinite(z) & (z > 0), z, 0).astype(np.float32)
        robot = dict(zip(("base", "left", "right"), map(_pose, poses), strict=True))
        pipe.send(
            {
                "images": images,
                "depths": depths,
                "cameras_meta": metadata,
                "poses": robot,
            }
        )


def _kit_config():
    from genie_sim_engine_isaacsim.kit.launch_config import prepare_launch_config

    # Use the same writable token roots as Genie Sim's Isaac app. Both token
    # families otherwise default to the read-only Kit installation.
    root = Path(os.environ["GENIESIM_KIT_RUNTIME_DIR"])
    tokens = {name: root / name for name in ("cache", "data", "logs", "documents")}
    tokens.update({f"omni_{k}": v for k, v in tokens.items()})
    tokens["omni_documents"] = Path(os.environ["GENIESIM_OMNI_DOCUMENTS_DIR"])
    tokens["shared_documents"] = tokens["omni_documents"] / "Kit/shared"
    for path in tokens.values():
        path.mkdir(parents=True, exist_ok=True)
    return prepare_launch_config(
        {
            "headless": True,
            "multi_gpu": False,
            "renderer": "RaytracedLighting",
            "enable_crashreporter": False,
            "extra_args": [f"--/app/tokens/{k}={v}" for k, v in tokens.items()],
        }
    )


if __name__ == "__main__":
    from _isaac_render_common import preload_warp_before_kit

    preload_warp_before_kit()
    from isaacsim import SimulationApp

    with Connection(int(sys.argv.pop())) as pipe:
        app = SimulationApp(_kit_config())
        try:
            serve(pipe, app)
        finally:
            app.close()
