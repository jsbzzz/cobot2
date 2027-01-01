"""Declarative YAML world builder for cobot2_isaac (runs under Isaac Sim Python 3.11)."""

from __future__ import annotations

import math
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


def _apply_tight_collision_offsets(
    prim,
    contact_offset_m: float = 0.002,
    rest_offset_m: float = 0.0,
) -> int:
    """Apply tight PhysX contact/rest offsets on `prim` and colliding descendants to eliminate hover gaps."""
    from pxr import PhysxSchema, Usd, UsdPhysics

    updated = 0
    for p in Usd.PrimRange(prim):
        if p.HasAPI(UsdPhysics.CollisionAPI) or p.HasAPI(PhysxSchema.PhysxCollisionAPI):
            capi = PhysxSchema.PhysxCollisionAPI.Apply(p)
            capi.CreateContactOffsetAttr(float(contact_offset_m))
            capi.CreateRestOffsetAttr(float(rest_offset_m))
            updated += 1
    return updated


def _create_pbr_material(stage, path: str, mat_cfg: dict[str, Any], repo_root: Path):
    """Create a standard OpenUSD UsdPreviewSurface material with optional local PBR textures."""
    from pxr import Gf, Sdf, UsdShade

    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f"{path}/PreviewSurface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(mat_cfg.get("metallic", 0.0)))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(mat_cfg.get("roughness", 0.55)))
    if "color_rgb" in mat_cfg:
        rgb = [float(v) for v in mat_cfg["color_rgb"]]
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*rgb))

    uv_scale = mat_cfg.get("uv_scale", [1.0, 1.0])
    uv_sx, uv_sy = float(uv_scale[0]), float(uv_scale[1])

    st_reader = UsdShade.Shader.Define(stage, f"{path}/STReader")
    st_reader.CreateIdAttr("UsdPrimvarReader_float2")
    st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    uv_xform = UsdShade.Shader.Define(stage, f"{path}/UVTransform")
    uv_xform.CreateIdAttr("UsdTransform2d")
    uv_xform.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(st_reader.ConnectableAPI(), "result")
    uv_xform.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(uv_sx, uv_sy))
    uv_xform.CreateOutput("result", Sdf.ValueTypeNames.Float2)

    def _wire_tex(key: str, input_name: str, out_name: str, out_type, colorspace: str, node_name: str):
        rel = mat_cfg.get(key)
        if not rel:
            return
        tex_path = (repo_root / rel).resolve()
        if not tex_path.is_file():
            raise FileNotFoundError(f"PBR texture not found: {tex_path}")
        tex = UsdShade.Shader.Define(stage, f"{path}/{node_name}")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(tex_path)))
        tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(colorspace)
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv_xform.ConnectableAPI(), "result")
        out = tex.CreateOutput(out_name, out_type)
        shader.CreateInput(input_name, out_type).ConnectToSource(out)

    _wire_tex("diffuse_texture", "diffuseColor", "rgb", Sdf.ValueTypeNames.Color3f, "sRGB", "DiffuseTex")
    _wire_tex("normal_texture", "normal", "rgb", Sdf.ValueTypeNames.Normal3f, "raw", "NormalTex")
    _wire_tex("roughness_texture", "roughness", "r", Sdf.ValueTypeNames.Float, "raw", "RoughTex")

    surface_out = shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    mat.CreateSurfaceOutput().ConnectToSource(surface_out)
    return mat


def _define_uv_box_mesh(stage, path: str, spec: dict[str, Any]):
    """Define a box UsdGeom.Mesh with clean per-face world-scaled 'st' UVs for PBR textures."""
    from pxr import Gf, Sdf, UsdGeom, Vt

    sx, sy, sz = [float(v) for v in spec["size_m"]]
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    mesh = UsdGeom.Mesh.Define(stage, path)
    pts = [
        # +Z top
        (-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz),
        # -Z bottom
        (-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz),
        # +Y side
        (-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz),
        # -Y side
        (hx, -hy, hz), (-hx, -hy, hz), (-hx, -hy, -hz), (hx, -hy, -hz),
        # +X side
        (hx, hy, hz), (hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz),
        # -X side
        (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz), (-hx, -hy, -hz),
    ]
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([4] * 6))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(list(range(24))))
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(-hx, -hy, -hz), Gf.Vec3f(hx, hy, hz)]))
    face_normals = [
        (0.0, 0.0, 1.0),
        (0.0, 0.0, -1.0),
        (0.0, 1.0, 0.0),
        (0.0, -1.0, 0.0),
        (1.0, 0.0, 0.0),
        (-1.0, 0.0, 0.0),
    ]
    mesh.CreateNormalsAttr(Vt.Vec3fArray([Gf.Vec3f(*n) for n in face_normals for _ in range(4)]))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    uvs = [
        # +Z / -Z
        (0.0, 0.0), (sx, 0.0), (sx, sy), (0.0, sy),
        (0.0, 0.0), (sx, 0.0), (sx, sy), (0.0, sy),
        # +Y / -Y
        (0.0, 0.0), (sx, 0.0), (sx, sz), (0.0, sz),
        (0.0, 0.0), (sx, 0.0), (sx, sz), (0.0, sz),
        # +X / -X
        (0.0, 0.0), (sy, 0.0), (sy, sz), (0.0, sz),
        (0.0, 0.0), (sy, 0.0), (sy, sz), (0.0, sz),
    ]
    pv = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
    )
    pv.Set(Vt.Vec2fArray([Gf.Vec2f(*uv) for uv in uvs]))
    xf = UsdGeom.Xformable(mesh.GetPrim())
    pos = [float(v) for v in spec["position_m"]]
    xf.AddTranslateOp().Set(Gf.Vec3d(*pos))
    yaw_deg = float(spec.get("yaw_deg", 0.0))
    if abs(yaw_deg) > 1e-6:
        xf.AddRotateZOp().Set(yaw_deg)
    return mesh


def _define_usd_object(stage, path: str, spec: dict[str, Any], repo_root: Path, floor_z: float):
    """Reference a textured USD prop asset with optional floor-snap grounding & convex collision."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    usd_path = (repo_root / spec["usd_path"]).resolve()
    if not usd_path.is_file():
        raise FileNotFoundError(
            f"USD asset not found: {usd_path}. Run 'python3 scripts/fetch_isaac_assets.py' first."
        )
    xf_prim = UsdGeom.Xform.Define(stage, path)
    prim = xf_prim.GetPrim()
    prim.GetReferences().AddReference(str(usd_path))

    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    t_op = xf.AddTranslateOp()
    t_op.Set(Gf.Vec3d(0.0, 0.0, 0.0))
    rpy = spec.get("rpy_deg")
    if rpy is not None:
        xf.AddRotateXYZOp().Set(Gf.Vec3f(float(rpy[0]), float(rpy[1]), float(rpy[2])))
    elif abs(float(spec.get("yaw_deg", 0.0))) > 1e-6:
        xf.AddRotateZOp().Set(float(spec["yaw_deg"]))
    sc = spec.get("scale", 1.0)
    if isinstance(sc, (list, tuple)):
        xf.AddScaleOp().Set(Gf.Vec3f(float(sc[0]), float(sc[1]), float(sc[2])))
    elif abs(float(sc) - 1.0) > 1e-6:
        s = float(sc)
        xf.AddScaleOp().Set(Gf.Vec3f(s, s, s))

    # Optional automatic floor grounding via UsdGeom.BBoxCache
    pos = [float(v) for v in spec["position_m"]]
    if spec.get("place_on_floor", False):
        target_floor_z = float(spec.get("place_on_floor_z", floor_z))
        bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
        bound = bbox_cache.ComputeWorldBound(prim).ComputeAlignedRange()
        min_z = float(bound.GetMin()[2])
        pos[2] = target_floor_z - min_z + float(spec.get("z_margin_m", 0.0005))
    t_op.Set(Gf.Vec3d(*pos))

    # Apply MeshCollisionAPI to child meshes for faithful concave/curved physics
    coll_mode = str(spec.get("collider_mode", "convexDecomposition"))
    if coll_mode != "none":
        for child in Usd.PrimRange(prim):
            if child.IsA(UsdGeom.Mesh):
                UsdPhysics.CollisionAPI.Apply(child)
                mc = UsdPhysics.MeshCollisionAPI.Apply(child)
                mc.CreateApproximationAttr().Set(coll_mode)
    return xf_prim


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
    yaw_deg = float(sp_cfg.get("yaw_deg", 0.0))
    yaw_rad = math.radians(yaw_deg)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    hx, hy, hz = [float(v) for v in sp_cfg["housing_size_m"]]
    root_path = "/World/SwitchPanel"
    UsdGeom.Xform.Define(stage, root_path)

    housing_path = f"{root_path}/housing"
    housing_spec = {
        "shape": "box",
        "size_m": [hx, hy, hz],
        "position_m": [base_pos[0], base_pos[1], base_pos[2] + hz / 2.0],
        "yaw_deg": yaw_deg,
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
        wx = base_pos[0] + cy * lx - sy * ly
        wy = base_pos[1] + sy * lx + cy * ly
        wz = base_pos[2] + lz

        cap_path = f"{root_path}/{cname}"
        cap_spec = dict(btn)
        cap_spec["position_m"] = [wx, wy, wz]
        cap_spec["yaw_deg"] = yaw_deg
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

    from sim.sim_calibration import resolve_physics_material_params

    phys_params = resolve_physics_material_params(robot_cfg, scene_cfg)
    grip_mat = _create_physics_material(
        stage, "/World/Materials/GripFriction", phys_params.grip_static_mu, phys_params.grip_dynamic_mu, 0.0
    )
    floor_mat = _create_physics_material(
        stage, "/World/Materials/FloorFriction", phys_params.floor_static_mu, phys_params.floor_dynamic_mu, 0.0
    )
    print(
        f"[INFO] Physics materials ({phys_params.source}): "
        f"floor=({phys_params.floor_static_mu:.3f}, {phys_params.floor_dynamic_mu:.3f}) "
        f"grip=({phys_params.grip_static_mu:.3f}, {phys_params.grip_dynamic_mu:.3f})",
        flush=True,
    )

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
        if fx.get("shape") == "usd":
            geom = _define_usd_object(stage, path, fx, repo_root, floor_z)
        elif fx.get("shape") == "box" and "material_pbr" in fx:
            geom = _define_uv_box_mesh(stage, path, fx)
            mat = _create_pbr_material(stage, f"/World/Materials/Mat_{fx['name']}", fx["material_pbr"], repo_root)
            from pxr import UsdShade
            UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)
        else:
            geom = _define_primitive(stage, path, fx)
            if "material_pbr" in fx:
                mat = _create_pbr_material(stage, f"/World/Materials/Mat_{fx['name']}", fx["material_pbr"], repo_root)
                from pxr import UsdShade
                UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)
        if fx.get("collider", True):
            if fx.get("shape") != "usd":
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

    # Apply high friction and tight PhysX contact offsets to RG2 finger pads for realistic grasping
    for finger_name in ("rg2_left_inner_finger", "rg2_right_inner_finger"):
        fprim = find_prim_by_name(stage, finger_name)
        if fprim is not None:
            _bind_physics_material(fprim, grip_mat)
            _apply_tight_collision_offsets(fprim, contact_offset_m=0.002, rest_offset_m=0.0)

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
    phys_cfg = scene_cfg.get("physics") or {}
    obj_contact_offset_m = float(phys_cfg.get("contact_offset_m", 0.002))
    obj_rest_offset_m = float(phys_cfg.get("rest_offset_m", 0.0))
    object_paths: dict[str, str] = {}
    for spec in scene_cfg.get("objects", []):
        name = spec["name"]
        path = f"/World/Objects/{name}"
        if spec.get("shape") == "usd":
            geom = _define_usd_object(stage, path, spec, repo_root, floor_z)
            UsdPhysics.RigidBodyAPI.Apply(geom.GetPrim())
            mass_api = UsdPhysics.MassAPI.Apply(geom.GetPrim())
            mass_api.CreateMassAttr(float(spec.get("mass_kg", 0.15)))
            _bind_physics_material(geom.GetPrim(), grip_mat)
            _apply_tight_collision_offsets(geom.GetPrim(), obj_contact_offset_m, obj_rest_offset_m)
        else:
            geom = _define_primitive(stage, path, spec)
            UsdPhysics.RigidBodyAPI.Apply(geom.GetPrim())
            UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
            mass_api = UsdPhysics.MassAPI.Apply(geom.GetPrim())
            mass_api.CreateMassAttr(float(spec.get("mass_kg", 0.15)))
            _bind_physics_material(geom.GetPrim(), grip_mat)
            _apply_tight_collision_offsets(geom.GetPrim(), obj_contact_offset_m, obj_rest_offset_m)
            if "material_pbr" in spec:
                mat = _create_pbr_material(stage, f"/World/Materials/Mat_{name}", spec["material_pbr"], repo_root)
                from pxr import UsdShade
                UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)
        object_paths[name] = path

    return {
        "robot_root_path": robot_root_path,
        "wrist_cam_path": str(cam_prim.GetPath()),
        "overview_cam_path": overview_cam_path,
        "object_paths": object_paths,
        "switch_buttons": switch_buttons,
        "floor_z_m": floor_z,
    }
