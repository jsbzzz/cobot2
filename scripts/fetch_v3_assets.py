#!/usr/bin/env python3
"""Download curated v3 domain-expansion USD assets into assets/external/ (gitignored).

Sources (all public, gated=False):
  - NVIDIA Isaac Sim 5.1 S3 YCB (`021_bleach_cleanser`)
  - Hugging Face `nvidia/simready-assets` (bottled water, mouse, screwdriver, mallet, wrench)
  - Hugging Face `ALLSIDES/simready-scanned-objects` (doughnut)

Skips heavy non-runtime directories (`.thumbs/`, `source_assets/`, `runnables/`, `*_issues.csv`).
Preserves each package's internal relative folder layout so USD references/textures resolve offline.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "assets" / "external"
S3_ROOT = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/5.1/Isaac"
UA = {"User-Agent": "cobot2-isaac-asset-fetch/1.0"}

EXTRA_S3_YCB: tuple[str, ...] = ("021_bleach_cleanser",)

HF_PACKAGES: tuple[tuple[str, str], ...] = (
    ("nvidia/simready-assets", "food_beverage_bottledWater_b01"),
    ("nvidia/simready-assets", "computer_mouse_office_b01"),
    ("nvidia/simready-assets", "handTool_screwdriver_phillips_ph2_a01"),
    ("nvidia/simready-assets", "handTool_hammer_rubberMallet_a01"),
    ("nvidia/simready-assets", "handTool_wrench_adjustable_a01"),
    ("ALLSIDES/simready-scanned-objects", "doughnut_45YY4UKCSW"),
)


def _list_hf_files(repo: str, prefix: str) -> list[str]:
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main/{urllib.parse.quote(prefix)}?recursive=true&limit=1000"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    out: list[str] = []
    for it in items:
        if it.get("type") != "file":
            continue
        p = str(it["path"])
        if "/.thumbs/" in p or "/runnables/" in p:
            continue
        if "/source_assets/" in p and not p.endswith(".mdl"):
            continue
        if p.endswith("_issues.csv"):
            continue
        out.append(p)
    return out


def _download_one(task: tuple[str, Path, bool]) -> tuple[str, int, str]:
    url, dst, force = task
    if dst.is_file() and dst.stat().st_size > 0 and not force:
        return "skip", dst.stat().st_size, str(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers=UA)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
        tmp.replace(dst)
        return "dl", dst.stat().st_size, str(dst)
    except Exception as exc:
        if tmp.exists():
            tmp.unlink()
        raise RuntimeError(f"Failed downloading {url}: {exc}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    tasks: list[tuple[str, Path, bool]] = []

    for item in EXTRA_S3_YCB:
        tasks.append((
            f"{S3_ROOT}/Props/YCB/Axis_Aligned/{item}.usd",
            out_dir / "ycb" / f"{item}.usd",
            args.force,
        ))
        tasks.append((
            f"{S3_ROOT}/Props/YCB/Axis_Aligned/Materials/Textures/{item}_COLOR.png",
            out_dir / "ycb" / "Materials" / "Textures" / f"{item}_COLOR.png",
            args.force,
        ))

    for repo, pkg in HF_PACKAGES:
        files = _list_hf_files(repo, f"{pkg}/simready_usd")
        print(f"[LIST] {repo}/{pkg}: {len(files)} runtime files", flush=True)
        for rel in files:
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(rel)}"
            dst = out_dir / "simready" / rel
            tasks.append((url, dst, args.force))

    dl_n = skip_n = 0
    total_b = 0
    with cf.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for status, sz, path_s in ex.map(_download_one, tasks):
            total_b += sz
            if status == "dl":
                dl_n += 1
                print(f"[DL] {Path(path_s).relative_to(out_dir)} ({sz/1024/1024:.2f} MB)", flush=True)
            else:
                skip_n += 1

    print(
        f"[OK] v3 assets ready at {out_dir} | downloaded={dl_n}, skipped={skip_n}, total={total_b/1024/1024:.2f} MB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
