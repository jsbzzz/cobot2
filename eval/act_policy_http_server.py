#!/usr/bin/env python3
"""Loopback HTTP/JSON inference server for a trained LeRobot 0.6.x ACT checkpoint.

Runs inside the isolated ML Python environment (`~/venvs/vla_lab/bin/python`) so PyTorch/LeRobot
never mix with the ROS 2 Jazzy system Python. Exposes:
  - GET  /health
  - POST /reset
  - POST /predict  (base64 uint8 RGB images + state[7] + env_state[4] -> action[7], infer_ms)
"""

from __future__ import annotations

import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
from lerobot.policies.act.modeling_act import ACTPolicy, ACTTemporalEnsembler
from lerobot.policies.factory import make_pre_post_processors


def _decode_rgb_b64(item: dict[str, Any]) -> np.ndarray:
    raw = base64.b64decode(item["data_b64"])
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(int(item["height"]), int(item["width"]), 3)
    return arr.copy()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to pretrained_model directory")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--temporal-ensemble-coeff",
        type=float,
        default=0.01,
        help="Temporal ensemble decay coeff (default: 0.01 -> n_action_steps=1 smooth closed-loop). Pass --no-temporal-ensemble for open-loop chunks.",
    )
    parser.add_argument(
        "--no-temporal-ensemble",
        action="store_true",
        help="Disable temporal ensembling and use checkpoint's open-loop n_action_steps (e.g. 40).",
    )
    args = parser.parse_args()

    ckpt = args.checkpoint.resolve()
    if not ckpt.is_dir():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt}")

    print(f"[ACT SERVER] Loading {ckpt} on {args.device} ...", flush=True)
    policy = ACTPolicy.from_pretrained(str(ckpt))
    if not args.no_temporal_ensemble and args.temporal_ensemble_coeff is not None and args.temporal_ensemble_coeff > 0.0:
        policy.config.temporal_ensemble_coeff = float(args.temporal_ensemble_coeff)
        policy.config.n_action_steps = 1
        policy.temporal_ensembler = ACTTemporalEnsembler(policy.config.temporal_ensemble_coeff, policy.config.chunk_size)
        policy.reset()
    elif args.no_temporal_ensemble:
        policy.config.temporal_ensemble_coeff = None
        policy.temporal_ensembler = None
        policy.reset()
    policy.to(args.device)
    policy.eval()
    preprocess, postprocess = make_pre_post_processors(policy.config, pretrained_path=str(ckpt))
    policy.reset()
    step_counter = {"n": 0}
    print(f"[ACT SERVER] Ready on http://{args.host}:{args.port} (chunk={policy.config.chunk_size}, n_action={policy.config.n_action_steps}, te={policy.config.temporal_ensemble_coeff})", flush=True)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                env_feat = policy.config.env_state_feature
                self._send_json(200, {
                    "ok": True,
                    "chunk_size": int(policy.config.chunk_size),
                    "n_action_steps": int(policy.config.n_action_steps),
                    "temporal_ensemble_coeff": policy.config.temporal_ensemble_coeff,
                    "env_state_dim": int(env_feat.shape[0]) if env_feat is not None else 0,
                })
            else:
                self._send_json(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            req = json.loads(raw.decode("utf-8"))

            if self.path == "/reset":
                policy.reset()
                step_counter["n"] = 0
                self._send_json(200, {"ok": True})
                return

            if self.path == "/predict":
                t0 = time.monotonic()
                wrist_np = _decode_rgb_b64(req["wrist_rgb"])
                state = torch.tensor(req["state"], dtype=torch.float32, device=args.device).unsqueeze(0)
                wrist_t = torch.from_numpy(wrist_np).permute(2, 0, 1).to(device=args.device, dtype=torch.float32).div_(255.0).unsqueeze(0)

                obs: dict[str, torch.Tensor] = {
                    "observation.images.wrist": wrist_t,
                    "observation.state": state,
                }
                if "observation.images.top" in policy.config.image_features and req.get("top_rgb") is not None:
                    top_np = _decode_rgb_b64(req["top_rgb"])
                    obs["observation.images.top"] = (
                        torch.from_numpy(top_np).permute(2, 0, 1).to(device=args.device, dtype=torch.float32).div_(255.0).unsqueeze(0)
                    )
                if policy.config.env_state_feature is not None and req.get("env_state") is not None:
                    obs["observation.environment_state"] = torch.tensor(
                        req["env_state"], dtype=torch.float32, device=args.device
                    ).unsqueeze(0)
                with torch.inference_mode():
                    obs_proc = preprocess(obs)
                    action = policy.select_action(obs_proc)
                    action = postprocess(action)
                act_list = [float(v) for v in action.squeeze(0).detach().cpu().numpy().tolist()]
                infer_ms = (time.monotonic() - t0) * 1000.0
                idx = step_counter["n"]
                step_counter["n"] += 1
                self._send_json(200, {"ok": True, "action": act_list, "infer_ms": round(infer_ms, 2), "step": idx})
                return

            self._send_json(404, {"ok": False, "error": "not_found"})

    server = HTTPServer((args.host, int(args.port)), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
