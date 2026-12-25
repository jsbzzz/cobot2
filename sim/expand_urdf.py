"""Expand M0609 + RG2 + D435i xacro to an Isaac-Sim-ready URDF with resolved absolute mesh paths.

Runs under ROS 2 Jazzy system Python (3.12) with doosan_ws sourced so ament_index_python
and xacro can resolve package:// URIs without hardcoded user paths.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "robot" / "m0609_rg2_d435i.yaml"
DEFAULT_OUTPUT = REPO_ROOT / "assets" / "m0609_rg2_d435i.urdf"


def resolve_package_uris(urdf_xml: str) -> str:
    """Replace package://<pkg>/<rel> URIs with absolute paths via ament_index."""

    def _replace(match: re.Match[str]) -> str:
        pkg, rel = match.group(1), match.group(2)
        try:
            share_dir = get_package_share_directory(pkg)
        except PackageNotFoundError as exc:
            raise RuntimeError(
                f"ROS 2 package '{pkg}' not found. Source /opt/ros/$ROS_DISTRO/setup.bash "
                "and your doosan_ws/install/setup.bash (and install ros-$ROS_DISTRO-realsense2-description)."
            ) from exc
        return os.path.join(share_dir, rel)

    return re.sub(r'package://([^/]+)/([^"]+)', _replace, urdf_xml)


def validate_mesh_files(urdf_xml: str) -> tuple[int, list[str]]:
    """Verify every <mesh filename=...> referenced in the expanded URDF exists on disk."""
    root = ET.fromstring(urdf_xml)
    mesh_paths = [
        elem.attrib["filename"]
        for elem in root.iter("mesh")
        if "filename" in elem.attrib
    ]
    missing = [path for path in mesh_paths if not os.path.isfile(path)]
    return len(mesh_paths), missing


def find_xacro_path(pkg_name: str, relpath: str, xacro_override: str) -> Path:
    if xacro_override:
        path = Path(xacro_override).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Xacro override not found: {path}")
        return path

    share_dir = Path(get_package_share_directory(pkg_name))
    candidates = [
        share_dir / relpath,
        # Some packages install xacro files under share/<pkg>/urdf or keep them only in src/.
        share_dir / "urdf" / Path(relpath).name,
    ]
    doosan_ws = os.environ.get("DOOSAN_WS", "")
    if doosan_ws:
        candidates.append(Path(doosan_ws).expanduser() / "src" / "rg2" / pkg_name / relpath)

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    searched = "\n  - ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not locate '{relpath}' for package '{pkg_name}'. Searched:\n  - {searched}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Robot YAML config")
    parser.add_argument("--xacro", default="", help="Optional explicit path to .urdf.xacro")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output URDF path")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    robot_cfg = cfg["robot"]
    xacro_path = find_xacro_path(
        robot_cfg["urdf_xacro_package"],
        robot_cfg["urdf_xacro_relpath"],
        args.xacro,
    )

    proc = subprocess.run(
        ["xacro", str(xacro_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(f"[ERROR] xacro failed for {xacro_path}:\n{proc.stderr}\n")
        return proc.returncode

    resolved_xml = resolve_package_uris(proc.stdout)
    total_meshes, missing_meshes = validate_mesh_files(resolved_xml)
    if missing_meshes:
        sys.stderr.write(
            f"[ERROR] {len(missing_meshes)}/{total_meshes} URDF mesh files missing:\n"
            + "\n".join(f"  - {m}" for m in missing_meshes[:10])
            + "\n"
        )
        return 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(resolved_xml, encoding="utf-8")
    link_count = len(list(ET.fromstring(resolved_xml).iter("link")))
    print(
        f"[OK] Expanded {xacro_path} -> {args.output} "
        f"(links={link_count}, meshes={total_meshes}, missing=0)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
