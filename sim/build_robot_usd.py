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
    wrist_xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, float(cam_cfg["optical_z_offset_m"])))
    wrist_xf.AddRotateXYZOp().Set(Gf.Vec3f(180.0, 0.0, 0.0))

    drives = robot_cfg["drive_defaults"]
    n_drives = configure_arm_drives(
        stage,
        robot_cfg["arm_joints"],
        stiffness=drives["stiffness"],
        damping=drives["damping"],
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    usd_ctx.save_as_stage(str(args.output.resolve()))
    # Always refresh stage handle after save_as_stage() in Isaac Sim 5.1.0.
    stage = usd_ctx.get_stage()
    default_prim = stage.GetDefaultPrim()
    print(
        f"[OK] Built USD: {args.output} "
        f"(robot_prim={robot_prim_path}, default_prim={default_prim.GetPath() if default_prim else 'NONE'}, "
        f"wrist_cam={wrist_cam_path}, arm_drives={n_drives})",
        flush=True,
    )

    simulation_app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
