#!/usr/bin/env python3
"""Convert raw `.npz` episodes from `collect_lerobot_demos.py` into a native LeRobot 0.6.x dataset.

Run inside the LeRobot Python environment (decoupled from ROS 2 system Python):
  ~/venvs/vla_lab/bin/python data_gen/convert_to_lerobot.py \
    --raw-dir runs/datasets/raw/<run_id> \
    --out-root runs/datasets/lerobot/<repo_name>
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--repo-id", default="", help="Defaults to cobot2/<raw_dir.name>")
    parser.add_argument("--out-root", type=Path, default=None, help="Output directory for LeRobot dataset")
    parser.add_argument("--use-videos", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vcodec", default="h264", help="Video codec for LeRobot streaming encoding (e.g. h264, h264_nvenc, auto, libsvtav1)")
    parser.add_argument("--preset", default="ultrafast", help="Encoder preset (e.g. ultrafast, fast)")
    parser.add_argument("--g", type=int, default=2, help="GOP size / keyframe interval (use >=10 for h264_nvenc)")
    parser.add_argument("--overwrite", action="store_true", help="Remove existing --out-root directory before creating")
    args = parser.parse_args()

    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    raw_dir = args.raw_dir.resolve()
    manifest_path = raw_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest.json in {raw_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    ep_files = sorted(raw_dir.glob("ep_*.npz"))
    if not ep_files:
        raise RuntimeError(f"No ep_*.npz files found in {raw_dir}")

    sample = np.load(ep_files[0], allow_pickle=False)
    h, w, c = sample["wrist_rgb"].shape[1:]
    state_dim = int(sample["state"].shape[1])
    action_dim = int(sample["action"].shape[1])
    env_dim = int(sample["env_state"].shape[1])
    fps = int(round(float(manifest["fps"])))
    state_names = list(manifest.get("state_names", [f"j{i}" for i in range(state_dim)]))
    env_names = list(manifest.get("env_state_names", [f"g{i}" for i in range(env_dim)]))

    repo_id = args.repo_id or f"cobot2/{raw_dir.name}"
    out_root = args.out_root.resolve() if args.out_root is not None else (Path("runs/datasets/lerobot") / raw_dir.name).resolve()
    if args.overwrite and out_root.exists():
        shutil.rmtree(out_root)

    features = {
        "observation.images.wrist": {
            "dtype": "video" if args.use_videos else "image",
            "shape": (h, w, c),
            "names": ["height", "width", "channels"],
        },
        "observation.images.top": {
            "dtype": "video" if args.use_videos else "image",
            "shape": (h, w, c),
            "names": ["height", "width", "channels"],
        },
        "observation.state": {
            "dtype": "float32",
            "shape": (state_dim,),
            "names": state_names,
        },
        "observation.environment_state": {
            "dtype": "float32",
            "shape": (env_dim,),
            "names": env_names,
        },
        "action": {
            "dtype": "float32",
            "shape": (action_dim,),
            "names": state_names,
        },
    }

    gop = max(args.g, 10) if "nvenc" in args.vcodec else args.g
    rgb_encoder = (
        RGBEncoderConfig(
            vcodec=args.vcodec,
            crf=23,
            preset=args.preset if args.vcodec in ("h264", "hevc") else None,
            g=gop,
        )
        if args.use_videos
        else None
    )
    ds = LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        features=features,
        root=out_root,
        robot_type="m0609_rg2_d435i",
        use_videos=bool(args.use_videos),
        streaming_encoding=bool(args.use_videos),
        rgb_encoder=rgb_encoder,
        encoder_threads=4 if args.vcodec in ("h264", "hevc") else None,
        image_writer_threads=0 if args.use_videos else 2,
    )

    total_frames = 0
    for ep_path in ep_files:
        with np.load(ep_path, allow_pickle=False) as data:
            # Extract arrays once before the loop — indexing NpzFile[key] per frame
            # re-decompresses the entire array on every iteration.
            wrist_rgb = data["wrist_rgb"]
            top_rgb = data["top_rgb"]
            state = data["state"]
            env_state = data["env_state"]
            action = data["action"]
            task_str = str(data["task"].item())
        n_frames = int(state.shape[0])
        for i in range(n_frames):
            ds.add_frame({
                "observation.images.wrist": wrist_rgb[i],
                "observation.images.top": top_rgb[i],
                "observation.state": state[i],
                "observation.environment_state": env_state[i],
                "action": action[i],
                "task": task_str,
            })
        ds.save_episode()
        total_frames += n_frames
        print(f"[SAVED] {ep_path.name} frames={n_frames} task={task_str!r}", flush=True)

    ds.finalize()
    print(f"[OK] LeRobot dataset written to {out_root} | episodes={len(ep_files)} frames={total_frames}", flush=True)

    # Round-trip readback verification
    ds_check = LeRobotDataset(repo_id=repo_id, root=out_root)
    item0 = ds_check[0]
    print(
        f"[VERIFY] readback len={len(ds_check)} keys={sorted(item0.keys())} "
        f"state_shape={tuple(item0['observation.state'].shape)} "
        f"env_shape={tuple(item0['observation.environment_state'].shape)} "
        f"action_shape={tuple(item0['action'].shape)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
