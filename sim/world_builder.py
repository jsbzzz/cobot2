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


def _define_primitive(stage, path: str, spec: dict[str, Any]):
    from pxr import Gf, UsdGeom

    shape = spec["shape"]
    scale = None
    if shape == "box":
        sx, sy, sz = [float(v) for v in spec["size_m"]]
        geom = UsdGeom.Cube.Define(stage, path)
        geom.CreateSizeAttr(1.0)
        scale = Gf.Vec3f(sx, sy, sz)
    elif shape == "cylinder":
        geom = UsdGeom.Cylinder.Define(stage, path)
        geom.CreateRadiusAttr(float(spec["radius_m"]))
        geom.CreateHeightAttr(float(spec["height_m"]))
    elif shape == "sphere":
        geom = UsdGeom.Sphere.Define(stage, path)
        geom.CreateRadiusAttr(float(spec["radius_m"]))
    else:
        raise ValueError(f"Unsupported shape '{shape}' for '{path}'")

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
    return geom


def _build_switch_panel(stage, sp_cfg: dict[str, Any], floor_mat) -> dict[str, tuple[str, float]]:
    """Build spring-loaded physical switch panel with prismatic buttons along -Z.

    Returns mapping: joint_name -> (cap_prim_path, rest_world_z_m) so the bridge can publish
    exact pressed depth on /sim/switch_panel/joint_states (consumed by gz_ft_and_button_bridge).
    """
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    base_pos = [float(v) for v in sp_cfg["position_m"]]
    hx, hy, hz = [float(v) for v in sp_cfg["housing_size_m"]]
    root_path = "/World/SwitchPanel"
    UsdGeom.Xform.Define(stage, root_path)

    housing_path = f"{root_path}/housing"
    housing_spec = {
        "shape": "box",
        "size_m": [hx, hy, hz],
        "position_m": [base_pos[0], base_pos[1], base_pos[2] + hz / 2.0],
        "color_rgb": sp_cfg.get("housing_color_rgb", [0.28, 0.30, 0.35]),
    }
    housing = _define_primitive(stage, housing_path, housing_spec)
    housing_rb = UsdPhysics.RigidBodyAPI.Apply(housing.GetPrim())
    housing_rb.CreateKinematicEnabledAttr(True)
    UsdPhysics.CollisionAPI.Apply(housing.GetPrim())
    _bind_physics_material(housing.GetPrim(), floor_mat)

    stiffness = float(sp_cfg.get("spring_stiffness", 1100.0))
    damping = float(sp_cfg.get("spring_damping", 12.0))
    stroke = float(sp_cfg.get("stroke_m", 0.014))

    buttons_meta: dict[str, tuple[str, float]] = {}
    for btn in sp_cfg.get("buttons", []):
        jname = btn["joint_name"]
        cname = btn["cap_name"]
        lx, ly, lz = [float(v) for v in btn["local_pos_m"]]
        wx, wy, wz = base_pos[0] + lx, base_pos[1] + ly, base_pos[2] + lz

        cap_path = f"{root_path}/{cname}"
        cap_spec = dict(btn)
        cap_spec["position_m"] = [wx, wy, wz]
        cap = _define_primitive(stage, cap_path, cap_spec)
        UsdPhysics.RigidBodyAPI.Apply(cap.GetPrim())
        UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
        mass_api = UsdPhysics.MassAPI.Apply(cap.GetPrim())
        mass_api.CreateMassAttr(float(btn.get("mass_kg", 0.04)))
        _bind_physics_material(cap.GetPrim(), floor_mat)

        # Prismatic joint anchored to world (immune to housing cube scale):
        # limit [-stroke, 0.0] along Z so pressing down (-Z) moves cap cleanly within [0, stroke].
        jpath = f"{root_path}/{jname}"
        pj = UsdPhysics.PrismaticJoint.Define(stage, jpath)
        pj.CreateAxisAttr("Z")
        pj.CreateBody1Rel().SetTargets([Sdf.Path(cap_path)])
        pj.CreateLocalPos0Attr().Set(Gf.Vec3f(wx, wy, wz))
        pj.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        pj.CreateLowerLimitAttr(-stroke)
        pj.CreateUpperLimitAttr(0.0)
        drive = UsdPhysics.DriveAPI.Apply(pj.GetPrim(), "linear")
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(stiffness)
        drive.CreateDampingAttr(damping)
        drive.CreateTargetPositionAttr(0.0)

        buttons_meta[jname] = (cap_path, wz)
    return buttons_meta


def build_tabletop_world(
    stage,
    robot_cfg: dict[str, Any],
    scene_cfg: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    """Populate an open USD stage with lighting, fixtures, M0609+RG2+D435i, and dynamic objects."""
    from pxr import Gf, UsdGeom, UsdLux, UsdPhysics

    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, float(scene_cfg["scene"].get("meters_per_unit", 1.0)))

    # Physics scene
    phys_scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    phys_scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    phys_scene.CreateGravityMagnitudeAttr().Set(9.81)

    grip_mat = _create_physics_material(stage, "/World/Materials/GripFriction", 1.2, 1.0, 0.0)
    floor_mat = _create_physics_material(stage, "/World/Materials/FloorFriction", 0.65, 0.55, 0.0)

    # Lighting
    light_cfg = scene_cfg.get("lighting", {})
    dome = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    dome.CreateIntensityAttr(float(light_cfg.get("dome_intensity", 600.0)))
    key = UsdLux.DistantLight.Define(stage, "/World/KeyLight")
    key.CreateIntensityAttr(float(light_cfg.get("key_intensity", 1500.0)))
    krot = light_cfg.get("key_rotate_xyz_deg", [45.0, 0.0, 35.0])
    UsdGeom.Xformable(key.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(*[float(v) for v in krot]))

    # Either default single ground plane (legacy tabletop_default.yaml) or explicit static_fixtures
    floor_z = float(scene_cfg["scene"].get("floor_z_m", 0.0))
    if scene_cfg["scene"].get("use_default_tabletop", True):
        floor_thick = 0.04
        table = UsdGeom.Cube.Define(stage, "/World/Tabletop")
        table.CreateSizeAttr(1.0)
        table.CreateDisplayColorAttr([Gf.Vec3f(0.45, 0.48, 0.52)])
        txf = UsdGeom.Xformable(table.GetPrim())
        txf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, floor_z - floor_thick / 2.0))
        txf.AddScaleOp().Set(Gf.Vec3f(3.0, 3.0, floor_thick))
        UsdPhysics.CollisionAPI.Apply(table.GetPrim())
        _bind_physics_material(table.GetPrim(), floor_mat)

    for fx in scene_cfg.get("static_fixtures", []):
        path = f"/World/Fixtures/{fx['name']}"
        geom = _define_primitive(stage, path, fx)
        if fx.get("collider", True):
            UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
            _bind_physics_material(geom.GetPrim(), floor_mat)

    # Optional spring switch panel (for PRESS skill / /sim/button_events)
    switch_buttons: dict[str, tuple[str, float]] = {}
    sp_cfg = scene_cfg.get("switch_panel", {})
    if sp_cfg.get("enabled", False):
        switch_buttons = _build_switch_panel(stage, sp_cfg, floor_mat)

    # Reference prebuilt M0609 + RG2 + D435i USD asset
    usd_path = (repo_root / robot_cfg["robot"]["generated_usd_relpath"]).resolve()
    if not usd_path.is_file():
        raise FileNotFoundError(
            f"Robot USD not found: {usd_path}. Rebuild via scripts/build_robot_usd.sh or common_ros_ws/tools/isaac_sim."
        )
    robot_xform = UsdGeom.Xform.Define(stage, "/World/Robot")
    robot_xform.GetPrim().GetReferences().AddReference(str(usd_path))

    # Apply high friction to RG2 finger pads for reliable grasping
    for finger_name in ("rg2_left_inner_finger", "rg2_right_inner_finger"):
        fprim = find_prim_by_name(stage, finger_name)
        if fprim is not None:
            _bind_physics_material(fprim, grip_mat)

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
        path = f"/World/Objects/{name}"
        geom = _define_primitive(stage, path, spec)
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
        "switch_buttons": switch_buttons,
        "floor_z_m": floor_z,
    }
