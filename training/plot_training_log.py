#!/usr/bin/env python3
"""Parse LeRobot training stdout log into CSV metrics + individual loss/lr PNG curves."""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

_LINE_RE = re.compile(
    r"step:(\d+(?:\.\d+)?[KMB]?)\s+smpl:(\S+)\s+ep:(\S+)\s+epch:([\d.]+)\s+loss:([\d.eE+-]+)\s+grdn:([\d.eE+-]+)\s+lr:([\d.eE+-]+)"
    r"(?:.*?data_s:([\d.eE+-]+))?(?:.*?updt?_s:([\d.eE+-]+))?(?:.*?l1_loss:([\d.eE+-]+))?(?:.*?kld_loss:([\d.eE+-]+))?"
)


def _parse_step(token: str) -> int:
    t = token.strip()
    if t.endswith("K"):
        return int(round(float(t[:-1]) * 1000))
    if t.endswith("M"):
        return int(round(float(t[:-1]) * 1_000_000))
    return int(t)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    text = args.log.read_text(encoding="utf-8", errors="ignore")
    rows = []
    for m in _LINE_RE.finditer(text):
        rows.append({
            "step": _parse_step(m.group(1)),
            "samples": m.group(2),
            "episodes": m.group(3),
            "epoch": float(m.group(4)),
            "loss": float(m.group(5)),
            "grad_norm": float(m.group(6)),
            "lr": float(m.group(7)),
            "data_s": float(m.group(8)) if m.group(8) else 0.0,
            "upd_s": float(m.group(9)) if m.group(9) else 0.0,
            "l1_loss": float(m.group(10)) if m.group(10) else None,
            "kld_loss": float(m.group(11)) if m.group(11) else None,
        })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "training_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["step", "samples", "episodes", "epoch", "loss", "grad_norm", "lr", "data_s", "upd_s", "l1_loss", "kld_loss"])
        w.writeheader()
        w.writerows(rows)

    if rows:
        steps = [r["step"] for r in rows]
        losses = [r["loss"] for r in rows]
        grads = [r["grad_norm"] for r in rows]

        fig, ax = plt.subplots(figsize=(8.5, 4.2), dpi=140)
        ax.plot(steps, losses, color="#2b6cb0", linewidth=1.8, label="loss")
        ax.set_xlabel("Training Step")
        ax.set_ylabel("Loss")
        ax.set_title("ACT Training Loss Curve")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.out_dir / "loss_curve.png")
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(8.5, 4.0), dpi=140)
        ax.plot(steps, grads, color="#c53030", linewidth=1.4, label="grad_norm")
        ax.set_xlabel("Training Step")
        ax.set_ylabel("Grad Norm")
        ax.set_title("ACT Gradient Norm Curve")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.out_dir / "grad_norm_curve.png")
        plt.close(fig)

    print(f"[PLOT] parsed={len(rows)} rows -> {args.out_dir}")
    if rows:
        print(f"[PLOT] step {rows[0]['step']} loss={rows[0]['loss']:.4f} -> step {rows[-1]['step']} loss={rows[-1]['loss']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
