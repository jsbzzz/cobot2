"""Build a reusable Isaac Sim 5.1.0 USD robot asset from the expanded M0609+RG2+D435i URDF.

Runs under Isaac Sim's bundled Python 3.11 ($ISAACSIM_ROOT/python.sh):
  - Imports the URDF with merge_fixed_joints=False (preserves camera_color_optical_frame)
  - Attaches the wrist D435i USD camera with the verified +0.015 m optical Z offset
  - Configures default angular drive parameters on M0609 arm joints
  - Saves the clean robot stage to assets/m0609_rg2_d435i.usd
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "robot" / "m0609_rg2_d435i.yaml"
DEFAULT_URDF = REPO_ROOT / "assets" / "m0609_rg2_d435i.urdf"
DEFAULT_USD = REPO_ROOT / "assets" / "m0609_rg2_d435i.usd"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Robot YAML config")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF, help="Expanded absolute-path URDF")
    parser.add_argument("--output", type=Path, default=DEFAULT_USD, help="Output USD path")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def find_prim_by_name(stage, name: str):
    for prim in stage.Traverse():
        if prim.GetName() == name:
            return prim
    return None


def configure_arm_drives(stage, joint_names: list[str], stiffness: float, damping: float) -> int:
    from pxr import UsdPhysics

    configured = 0
    wanted = set(joint_names)
    for prim in stage.Traverse():
        if prim.GetName() not in wanted:
            continue
        drive = UsdPhysics.DriveAPI.Get(prim, "angular") or UsdPhysics.DriveAPI.Apply(prim, "angular")
        if drive.GetStiffnessAttr().Get() in (None, 0.0):
            drive.CreateStiffnessAttr(float(stiffness))
        if drive.GetDampingAttr().Get() in (None, 0.0):
            drive.CreateDampingAttr(float(damping))
        configured += 1
    return configured


def configure_rg2_closed_loop(stage, robot_prim_path: str) -> int:
    """Close both OnRobot RG2 4-bar linkages in USD so inner_knuckle stays pinned to inner_finger.

    URDF only allows trees, so URDFParseAndImportFile creates open-chain joints with
    PhysxMimicJointAPI springs that detach when fingers stall on an object. Replacing mimic
    springs with USD RevoluteJoint loop constraints (excludeFromArticulation=True) and
    actuating only the two outer knuckles keeps the finger pads physically parallel.
    """
    from pxr import Gf, PhysxSchema, UsdPhysics

    # Remove soft PhysxMimicJointAPI springs on all RG2 slave joints and ensure passive
    # inner joints carry no DriveAPI.
    rg2_slave_joints = (
        "rg2_right_outer_knuckle_joint",
        "rg2_left_inner_knuckle_joint",
        "rg2_left_inner_finger_joint",
        "rg2_right_inner_knuckle_joint",
        "rg2_right_inner_finger_joint",
    )
    for jname in rg2_slave_joints:
        prim = find_prim_by_name(stage, jname)
        if prim is None:
            continue
        if prim.HasAPI(PhysxSchema.PhysxMimicJointAPI, "rotX"):
            prim.RemoveAPI(PhysxSchema.PhysxMimicJointAPI, "rotX")
        for prop_name in [p.GetName() for p in prim.GetProperties() if p.GetName().startswith("physxMimicJoint:")]:
            prim.RemoveProperty(prop_name)
        if jname != "rg2_right_outer_knuckle_joint" and prim.HasAPI(UsdPhysics.DriveAPI, "angular"):
            prim.RemoveAPI(UsdPhysics.DriveAPI, "angular")

    # Apply symmetric drive API on right outer knuckle to match rg2_finger_joint
    right_outer = find_prim_by_name(stage, "rg2_right_outer_knuckle_joint")
    if right_outer is not None:
        drive = UsdPhysics.DriveAPI.Get(right_outer, "angular") or UsdPhysics.DriveAPI.Apply(right_outer, "angular")
        drive.CreateStiffnessAttr(80.0)
        drive.CreateDampingAttr(4.0)
        drive.CreateMaxForceAttr(0.65)

    # Close left and right 4-bar parallelograms: pin inner_knuckle tip to inner_finger upper hole.
    # Anchors match URDF/STL geometry (0.000 mm mismatch at q=0):
    #   outer_arm == (0, -0.039592, 0.038177), base_delta == (0, +/-0.009500, 0.016500).
    loops_added = 0
    joints_prim = find_prim_by_name(stage, "joints")
    joints_root = str(joints_prim.GetPath()) if joints_prim is not None else f"{stage.GetDefaultPrim().GetPath()}/joints"
    for side in ("left", "right"):
        ik_prim = find_prim_by_name(stage, f"rg2_{side}_inner_knuckle")
        inf_prim = find_prim_by_name(stage, f"rg2_{side}_inner_finger")
        if ik_prim is None or inf_prim is None:
            continue
        loop_path = f"{joints_root}/rg2_{side}_4bar_loop_joint"
        loop_joint = UsdPhysics.RevoluteJoint.Define(stage, loop_path)
        loop_joint.CreateAxisAttr("X")
        loop_joint.CreateBody0Rel().SetTargets([ik_prim.GetPath()])
        loop_joint.CreateBody1Rel().SetTargets([inf_prim.GetPath()])
        loop_joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, -0.039592, 0.038177))
        loop_joint.CreateLocalRot0Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        loop_joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.009500, 0.016500))
        loop_joint.CreateLocalRot1Attr(Gf.Quatf(1.0, 0.0, 0.0, 0.0))
        loop_joint.CreateExcludeFromArticulationAttr(True)
        PhysxSchema.PhysxJointAPI.Apply(loop_joint.GetPrim())
        loops_added += 1
    return loops_added


def main() -> int:
    args = parse_args()
    if not args.urdf.is_file():
        raise FileNotFoundError(
            f"Expanded URDF not found: {args.urdf}. Run scripts/build_robot_usd.sh first."
        )

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    robot_cfg = cfg["robot"]
    cam_cfg = cfg["camera"]

    from isaacsim import SimulationApp

    simulation_app = SimulationApp({"headless": args.headless})

    import omni.kit.commands
    import omni.usd
    from isaacsim.core.utils.extensions import enable_extension
    from pxr import Gf, UsdGeom

    enable_extension("isaacsim.asset.importer.urdf")
    simulation_app.update()

    usd_ctx = omni.usd.get_context()
    usd_ctx.new_stage()
    stage = usd_ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)

    _, import_config = omni.kit.commands.execute("URDFCreateImportConfig")
    import_config.merge_fixed_joints = bool(robot_cfg.get("merge_fixed_joints", False))
    import_config.fix_base = bool(robot_cfg.get("fix_base", True))
    import_config.make_default_prim = True
    import_config.create_physics_scene = False
    import_config.self_collision = bool(robot_cfg.get("self_collision", False))

    status, robot_prim_path = omni.kit.commands.execute(
        "URDFParseAndImportFile",
        urdf_path=str(args.urdf.resolve()),
        import_config=import_config,
        get_articulation_root=True,
    )
    simulation_app.update()
    if not status:
        simulation_app.close()
        raise RuntimeError(f"URDFParseAndImportFile failed for {args.urdf}")

    parent_name = cam_cfg["parent_link_name"]
    cam_parent = find_prim_by_name(stage, parent_name)
    if cam_parent is None:
        simulation_app.close()
        raise RuntimeError(
            f"Camera parent link '{parent_name}' not found in imported stage "
            "(ensure merge_fixed_joints=False)."
        )

    # Attach D435i USD camera: rotate ROS optical (+Z fwd, +Y down) -> USD (-Z fwd, +Y up)
    # and shift forward along optical +Z to clear the d435.dae housing (z <= +0.004 m).
    wrist_cam_path = f"{cam_parent.GetPath()}/{cam_cfg['prim_name']}"
    wrist_cam = UsdGeom.Camera.Define(stage, wrist_cam_path)
    wrist_cam.CreateHorizontalApertureAttr(float(cam_cfg["horizontal_aperture_mm"]))
    wrist_cam.CreateVerticalApertureAttr(float(cam_cfg["vertical_aperture_mm"]))
    wrist_cam.CreateFocalLengthAttr(float(cam_cfg["focal_length_mm"]))
    clip_near, clip_far = cam_cfg["clipping_range_m"]
    wrist_cam.CreateClippingRangeAttr(Gf.Vec2f(float(clip_near), float(clip_far)))

    wrist_xf = UsdGeom.Xformable(wrist_cam.GetPrim())
    wrist_xf.ClearXformOpOrder()
    offset_xyz = cam_cfg.get("offset_xyz_m", [0.0, 0.0, float(cam_cfg.get("optical_z_offset_m", 0.015))])
    rot_xyz_deg = cam_cfg.get("rotate_xyz_deg", [180.0, 0.0, 0.0])
    wrist_xf.AddTranslateOp().Set(Gf.Vec3d(float(offset_xyz[0]), float(offset_xyz[1]), float(offset_xyz[2])))
    wrist_xf.AddRotateXYZOp().Set(Gf.Vec3f(float(rot_xyz_deg[0]), float(rot_xyz_deg[1]), float(rot_xyz_deg[2])))

    drives = robot_cfg["drive_defaults"]
    n_drives = configure_arm_drives(
        stage,
        robot_cfg["arm_joints"],
        stiffness=drives["stiffness"],
        damping=drives["damping"],
    )
    n_loops = configure_rg2_closed_loop(stage, robot_prim_path)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    usd_ctx.save_as_stage(str(args.output.resolve()))
    # Always refresh stage handle after save_as_stage() in Isaac Sim 5.1.0.
    stage = usd_ctx.get_stage()
    default_prim = stage.GetDefaultPrim()
    print(
        f"[OK] Built USD: {args.output} "
        f"(robot_prim={robot_prim_path}, default_prim={default_prim.GetPath() if default_prim else 'NONE'}, "
        f"wrist_cam={wrist_cam_path}, arm_drives={n_drives}, rg2_loops={n_loops})",
        flush=True,
    )

    simulation_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
