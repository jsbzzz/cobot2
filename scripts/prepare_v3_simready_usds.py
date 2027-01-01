#!/usr/bin/env python3
"""Create clean single-rigid-body OpenUSD wrappers for v3 SimReady assets.

Run via Isaac Sim Python (`./scripts/run_sim.sh scripts/prepare_v3_simready_usds.py`):
  - Disables internal child RigidBodyAPI / Joints so `world_builder.py` owns one SingleRigidPrim.
  - Strips `sm_mousepad_b01_obj_00` from `computer_mouse_office_b01` (mouse only).
  - Switches `doughnut_45YY4UKCSW` to `lod=1` (lighter mesh, same 73 colliders).
  - Recenters each asset's bounding-box center to (0, 0, 0) via an internal `AssetRef` Xform
    so placement and floor snapping behave identically to YCB assets.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import traceback

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "assets" / "external" / "v3_ready"

# (out_name, src_rel, deactivate_rel_paths, variant_overrides)
WRAPPERS: list[tuple[str, str, list[str], dict[str, str]]] = [
    (
        "bottled_water",
        "simready/food_beverage_bottledWater_b01/simready_usd/sm_food_beverage_bottledWater_b01_01.usd",
        ["Joints"],
        {"PhysX": "Enabled"},
    ),
    (
        "computer_mouse",
        "simready/computer_mouse_office_b01/simready_usd/sm_computer_mouse_office_b01_01.usd",
        ["Joints", "Geometry/sm_mousepad_b01_obj_00", "ReferencePrims/Empty_joint_00"],
        {"PhysX": "Enabled"},
    ),
    (
        "screwdriver_ph2",
        "simready/handTool_screwdriver_phillips_ph2_a01/simready_usd/sm_handTool_screwdriver_phillips_ph2_a01_01.usd",
        ["Joints"],
        {"PhysX": "Enabled"},
    ),
    (
        "rubber_mallet",
        "simready/handTool_hammer_rubberMallet_a01/simready_usd/sm_handTool_hammer_rubberMallet_a01_01.usd",
        ["Joints"],
        {"PhysX": "Enabled"},
    ),
    (
        "wrench_adj",
        "simready/handTool_wrench_adjustable_a01/simready_usd/sm_handTool_wrench_adjustable_a01_01.usd",
        ["Joints"],
        {"PhysX": "Enabled"},
    ),
    (
        "doughnut",
        "simready/doughnut_45YY4UKCSW/simready_usd/doughnut_45YY4UKCSW.usd",
        [],
        {"lod": "1"},
    ),
]


def main() -> int:
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    try:
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        summary: list[dict] = []

        for name, src_rel, deactivate_rels, var_ov in WRAPPERS:
            src_abs = (REPO_ROOT / "assets" / "external" / src_rel).resolve()
            if not src_abs.is_file():
                raise FileNotFoundError(f"Missing downloaded asset: {src_abs}")
            out_path = OUT_DIR / f"{name}.usd"
            rel_ref = f"../{src_rel}"

            # Step 1: create wrapper referencing original asset under /Root/AssetRef
            if out_path.exists():
                out_path.unlink()
            st = Usd.Stage.CreateNew(str(out_path))
            UsdGeom.SetStageUpAxis(st, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(st, 1.0)
            root = UsdGeom.Xform.Define(st, "/Root")
            st.SetDefaultPrim(root.GetPrim())

            aref = UsdGeom.Xform.Define(st, "/Root/AssetRef")
            aref.GetPrim().GetReferences().AddReference(Sdf.Reference(rel_ref))

            # Apply variant selections (e.g. lod=1, PhysX=Enabled)
            vsets = aref.GetPrim().GetVariantSets()
            for vk, vv in var_ov.items():
                if vsets.HasVariantSet(vk):
                    vsets.GetVariantSet(vk).SetVariantSelection(vv)

            # Deactivate unwanted sub-prims (e.g. mousepad, internal joints)
            for dr in deactivate_rels:
                target = st.GetPrimAtPath(f"/Root/AssetRef/{dr}")
                if target.IsValid():
                    target.SetActive(False)

            # De-instance nested USD instanceable prims so Isaac Sim 5.1 Fabric/RTX
            # renders dynamic RigidBody children at the parent world pose (not origin (0,0,0)).
            deinst = 0
            for _ in range(4):
                changed = False
                for p in list(Usd.PrimRange(aref.GetPrim(), Usd.PrimDefaultPredicate)):
                    if p.IsInstance():
                        p.SetInstanceable(False)
                        deinst += 1
                        changed = True
                if not changed:
                    break

            # Remove internal RigidBodyAPI / ArticulationRootAPI / MassAPI on active descendants
            removed_rb = 0
            pred = Usd.PrimDefaultPredicate
            for p in list(Usd.PrimRange(aref.GetPrim(), pred)):
                if p.HasAPI(UsdPhysics.RigidBodyAPI):
                    p.RemoveAPI(UsdPhysics.RigidBodyAPI)
                    removed_rb += 1
                if p.HasAPI(UsdPhysics.ArticulationRootAPI):
                    p.RemoveAPI(UsdPhysics.ArticulationRootAPI)

            # Also keep default collider approximations crisp; compute bounding box of active geometry
            bc = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(),
                [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy],
            )
            bound = bc.ComputeWorldBound(aref.GetPrim()).ComputeAlignedBox()
            mn, mx = bound.GetMin(), bound.GetMax()
            center = Gf.Vec3d(
                0.5 * (mn[0] + mx[0]),
                0.5 * (mn[1] + mx[1]),
                0.5 * (mn[2] + mx[2]),
            )
            sz_mm = [round(float((mx[i] - mn[i]) * 1000.0), 1) for i in range(3)]
            xf = UsdGeom.Xformable(aref.GetPrim())
            xf.ClearXformOpOrder()
            xf.AddTranslateOp().Set(-center)

            # Recompute centered bounds + count remaining RB / joints / colliders (including instance proxies!)
            bc.Clear()
            cb = bc.ComputeWorldBound(root.GetPrim()).ComputeAlignedBox()
            cmn, cmx = cb.GetMin(), cb.GetMax()
            n_rb = 0
            n_jt = 0
            n_col = 0
            n_mesh = 0
            for p in Usd.PrimRange(root.GetPrim(), Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)):
                if p.HasAPI(UsdPhysics.RigidBodyAPI):
                    n_rb += 1
                if p.IsA(UsdPhysics.Joint):
                    n_jt += 1
                if p.HasAPI(UsdPhysics.CollisionAPI):
                    n_col += 1
                if p.IsA(UsdGeom.Mesh):
                    n_mesh += 1

            st.GetRootLayer().Save()
            rec = {
                "name": name,
                "out_usd": str(out_path.relative_to(REPO_ROOT)),
                "size_mm": sz_mm,
                "centered_min_m": [round(float(cmn[i]), 4) for i in range(3)],
                "centered_max_m": [round(float(cmx[i]), 4) for i in range(3)],
                "deinstanced": deinst,
                "removed_rb_api": removed_rb,
                "remaining_rb_api": n_rb,
                "remaining_joints": n_jt,
                "active_meshes": n_mesh,
                "active_colliders": n_col,
            }
            summary.append(rec)
            print(f"[WRAP] {json.dumps(rec)}", flush=True)

        (OUT_DIR / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return 0
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
