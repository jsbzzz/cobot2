#!/usr/bin/env python3
"""Download curated NVIDIA Isaac Sim 5.1.0 YCB props & PBR textures into assets/external/.

Preserves relative folder structure (`Materials/Textures/*.png` beside `*.usd`) so USD
textures resolve fully offline with zero cloud latency during simulation or data collection.
All downloaded assets are gitignored via `assets/external/`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import urllib.error
import urllib.request

ASSET_ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac"
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "assets" / "external"

YCB_ITEMS: tuple[str, ...] = (
    "003_cracker_box",
    "004_sugar_box",
    "005_tomato_soup_can",
    "006_mustard_bottle",
    "008_pudding_box",
    "010_potted_meat_can",
    "011_banana",
    "024_bowl",
    "025_mug",
    "036_wood_block",
    "040_large_marker",
    "061_foam_brick",
)

MUG_ITEMS: tuple[str, ...] = (
    "SM_Mug_A2",
    "SM_Mug_B1",
)

PBR_TEXTURES: tuple[str, ...] = (
    "Environments/Simple_Room/Materials/Textures/WallWood_Color.png",
    "Environments/Simple_Room/Materials/Textures/WallWood_Normal.png",
    "Environments/Simple_Room/Materials/Textures/WallWood_Rough.png",
    "Environments/Simple_Room/Materials/Textures/Parquet_Color.png",
    "Environments/Simple_Room/Materials/Textures/Parquet_Normal.png",
    "Environments/Simple_Room/Materials/Textures/Parquet_Rough.png",
    "Environments/Simple_Room/Materials/Textures/DefaultMaterial_Base_Color.png",
    "Environments/Simple_Room/Materials/Textures/DefaultMaterial_Normal_DirectX.png",
    "Environments/Simple_Room/Materials/Textures/DefaultMaterial_Roughness.png",
)


def _download_file(url: str, dst: Path, force: bool = False) -> tuple[bool, int]:
    if dst.is_file() and dst.stat().st_size > 0 and not force:
        return False, dst.stat().st_size
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "cobot2-isaac-asset-fetch/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp, tmp.open("wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        tmp.replace(dst)
        return True, dst.stat().st_size
    except urllib.error.HTTPError as exc:
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(f"HTTP {exc.code} downloading {url}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    files: list[tuple[str, Path]] = []

    for item in YCB_ITEMS:
        files.append((
            f"{ASSET_ROOT}/Props/YCB/Axis_Aligned/{item}.usd",
            out_dir / "ycb" / f"{item}.usd",
        ))
        files.append((
            f"{ASSET_ROOT}/Props/YCB/Axis_Aligned/Materials/Textures/{item}_COLOR.png",
            out_dir / "ycb" / "Materials" / "Textures" / f"{item}_COLOR.png",
        ))

    for mug in MUG_ITEMS:
        files.append((
            f"{ASSET_ROOT}/Props/Mugs/{mug}.usd",
            out_dir / "mugs" / f"{mug}.usd",
        ))

    for rel in PBR_TEXTURES:
        files.append((
            f"{ASSET_ROOT}/{rel}",
            out_dir / "textures" / Path(rel).name,
        ))

    downloaded = 0
    skipped = 0
    total_bytes = 0
    for url, dst in files:
        did_dl, sz = _download_file(url, dst, force=args.force)
        total_bytes += sz
        if did_dl:
            downloaded += 1
            print(f"[DL] {dst.relative_to(out_dir)} ({sz/1024:.1f} KB)", flush=True)
        else:
            skipped += 1

    print(
        f"[OK] Assets ready at {out_dir} | downloaded={downloaded}, skipped={skipped}, "
        f"total={total_bytes/1024/1024:.2f} MB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
