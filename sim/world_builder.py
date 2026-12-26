"""Declarative YAML world builder for cobot2_isaac (runs under Isaac Sim Python 3.11)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def find_prim_by_name(stage, name: str):
    for prim in stage.Traverse():
        if prim.GetName() == name:
            return prim
    return None


def set_camera_look_at(cam_prim, cam_pos, target_pos) -> None:
    from pxr import Gf, UsdGeom

    forward = (target_pos - cam_pos).GetNormalized()
    world_up = Gf.Vec3d(0.0, 0.0, 1.0)
    if abs(Gf.Dot(forward, world_up)) > 0.99:
        world_up = Gf.Vec3d(0.0, 1.0, 0.0)
    right = Gf.Cross(forward, world_up).GetNormalized()
    up = Gf.Cross(right, forward).GetNormalized()
    mat = Gf.Matrix4d(
        right[0], right[1], right[2], 0.0,
        up[0], up[1], up[2], 0.0,
        -forward[0], -forward[1], -forward[2], 0.0,
        cam_pos[0], cam_pos[1], cam_pos[2], 1.0,
    )
    xf = UsdGeom.Xformable(cam_prim)
    xf.ClearXformOpOrder()
    xf.AddTransformOp().Set(mat)


def _create_physics_material(stage, path: str, static_friction: float, dynamic_friction: float, restitution: float = 0.0):
    from pxr import UsdPhysics, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    phys_mat = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    phys_mat.CreateStaticFrictionAttr(float(static_friction))
    phys_mat.CreateDynamicFrictionAttr(float(dynamic_friction))
    phys_mat.CreateRestitutionAttr(float(restitution))
    return mat


def _bind_physics_material(prim, mat) -> None:
    from pxr import UsdShade

    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        mat,
        UsdShade.Tokens.weakerThanDescendants,
        "physics",
    )


def build_tabletop_world(
    stage,
    robot_cfg: dict[str, Any],
    scene_cfg: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    """Populate an open USD stage with lighting, ground, M0609+RG2+D435i, and tabletop objects."""
    from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdPhysics

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, float(scene_cfg["scene"].get("meters_per_unit", 1.0)))

    # Physics scene
    phys_scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    phys_scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    phys_scene.CreateGravityMagnitudeAttr().Set(9.81)

    # High-friction physics material for graspable objects and RG2 finger pads
    grip_mat = _create_physics_material(stage, "/World/Materials/GripFriction", 1.2, 1.0, 0.0)
    floor_mat = _create_physics_material(stage, "/World/Materials/FloorFriction", 0.8, 0.7, 0.0)

    # Lighting
    light_cfg = scene_cfg.get("lighting", {})
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(float(light_cfg.get("dome_intensity", 600.0)))
    key = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
    key.CreateIntensityAttr(float(light_cfg.get("key_intensity", 1500.0)))
    krot = light_cfg.get("key_rotate_xyz_deg", [45.0, 0.0, 35.0])
    UsdGeom.Xformable(key.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(*[float(v) for v in krot]))

    # Ground / tabletop plane (box collider at z <= floor_z so rigid bodies rest cleanly)
    floor_z = float(scene_cfg["scene"].get("floor_z_m", 0.0))
    floor_thick = 0.04
    table = UsdGeom.Cube.Define(stage, "/World/Tabletop")
    table.CreateSizeAttr(1.0)
    table.CreateDisplayColorAttr([Gf.Vec3f(0.45, 0.48, 0.52)])
    txf = UsdGeom.Xformable(table.GetPrim())
    txf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, floor_z - floor_thick / 2.0))
    txf.AddScaleOp().Set(Gf.Vec3f(3.0, 3.0, floor_thick))
    UsdPhysics.CollisionAPI.Apply(table.GetPrim())
    _bind_physics_material(table.GetPrim(), floor_mat)

    # Reference the prebuilt M0609 + RG2 + D435i USD asset
    usd_path = (repo_root / robot_cfg["robot"]["generated_usd_relpath"]).resolve()
    if not usd_path.is_file():
        raise FileNotFoundError(
            f"Robot USD not found: {usd_path}. Run scripts/build_robot_usd.sh first."
        )
    robot_xform = UsdGeom.Xform.Define(stage, "/World/Robot")
    robot_xform.GetPrim().GetReferences().AddReference(str(usd_path))

    # Apply high friction to RG2 finger pads for reliable grasping
    for finger_name in ("rg2_left_inner_finger", "rg2_right_inner_finger"):
        fprim = find_prim_by_name(stage, finger_name)
        if fprim is not None:
            _bind_physics_material(fprim, grip_mat)

    # Locate wrist camera & robot articulation root
    cam_prim = find_prim_by_name(stage, robot_cfg["camera"]["prim_name"])
    if cam_prim is None:
        raise RuntimeError(f"Wrist camera prim '{robot_cfg['camera']['prim_name']}' not found in {usd_path}")
    root_joint_prim = find_prim_by_name(stage, "root_joint")
    robot_root_path = str(root_joint_prim.GetPath()) if root_joint_prim is not None else "/World/Robot"

    # Optional overview camera
    overview_cam_path = None
    ov_cfg = scene_cfg.get("overview_camera", {})
    if ov_cfg.get("enabled", True):
        overview_cam_path = "/World/OverviewCam"
        ov = UsdGeom.Camera.Define(stage, overview_cam_path)
        ov.CreateHorizontalApertureAttr(20.955)
        ov.CreateVerticalApertureAttr(15.71625)
        ov.CreateFocalLengthAttr(float(ov_cfg.get("focal_length_mm", 16.0)))
        set_camera_look_at(
            ov.GetPrim(),
            Gf.Vec3d(*[float(v) for v in ov_cfg.get("position_m", [1.65, 1.25, 1.05])]),
            Gf.Vec3d(*[float(v) for v in ov_cfg.get("target_m", [0.35, 0.0, 0.30])]),
        )

    # Spawn dynamic tabletop objects
    object_paths: dict[str, str] = {}
    for spec in scene_cfg.get("objects", []):
        name = spec["name"]
        shape = spec["shape"]
        path = f"/World/Objects/{name}"
        if shape == "box":
            sx, sy, sz = [float(v) for v in spec["size_m"]]
            geom = UsdGeom.Cube.Define(stage, path)
            geom.CreateSizeAttr(1.0)
            scale = Gf.Vec3f(sx, sy, sz)
        elif shape == "cylinder":
            geom = UsdGeom.Cylinder.Define(stage, path)
            geom.CreateRadiusAttr(float(spec["radius_m"]))
            geom.CreateHeightAttr(float(spec["height_m"]))
            scale = None
        elif shape == "sphere":
            geom = UsdGeom.Sphere.Define(stage, path)
            geom.CreateRadiusAttr(float(spec["radius_m"]))
            scale = None
        else:
            raise ValueError(f"Unsupported object shape '{shape}' for '{name}'")

        color = spec.get("color_rgb", [0.8, 0.2, 0.2])
        geom.CreateDisplayColorAttr([Gf.Vec3f(*[float(v) for v in color])])

        xf = UsdGeom.Xformable(geom.GetPrim())
        pos = [float(v) for v in spec["position_m"]]
        xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
        yaw_deg = float(spec.get("yaw_deg", 0.0))
        if abs(yaw_deg) > 1e-6:
            xf.AddRotateZOp().Set(yaw_deg)
        if scale is not None:
            xf.AddScaleOp().Set(scale)

        UsdPhysics.RigidBodyAPI.Apply(geom.GetPrim())
        UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
        mass_api = UsdPhysics.MassAPI.Apply(geom.GetPrim())
        mass_api.CreateMassAttr(float(spec.get("mass_kg", 0.15)))
        _bind_physics_material(geom.GetPrim(), grip_mat)
        object_paths[name] = path

    return {
        "robot_root_path": robot_root_path,
        "wrist_cam_path": str(cam_prim.GetPath()),
        "overview_cam_path": overview_cam_path,
        "object_paths": object_paths,
        "floor_z_m": floor_z,
    }
