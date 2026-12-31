"""Pure-Python strict episode quality gates and `(action, object, style)` bucket quota tracker.

Addresses the failure modes identified in the Round 2 `drawer_mt_act_v2` pilot without requiring
simulator ground truth when auditing real-hardware, Gazebo, or Isaac Sim MCAP episodes:
  1. Placement / clear / tidy: requires XY + Z settle + tilt + settle speed + released-open
     (and optional neighbor collateral-displacement limit) instead of XY-only or hovering checks.
  2. Handover: replaces `lift >= 50 mm OR disp >= 80 mm` with pre-release 3D distance to `goal_xyz`
     plus verified object grasp retention (`holding=True` and non-empty RG2 opening).
  3. Instruction-goal directional consistency (`left`/`right`/`aside` vs base_link `+Y`/`-Y`/XY delta).
  4. Bucket quota tracking over `(action, target_name, grasp_style)` to prevent object/task skew.

Zero `rclpy`, `rosbag2_py`, `torch`, `lerobot`, or `cv2` dependencies. All units are REP-103 SI
(`m`, `rad`, `deg` explicitly suffixed, `s`, `N`).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import math
import re
from typing import Any, Mapping, Optional, Sequence

import numpy as np

PLACE_ACTIONS: frozenset[str] = frozenset({
    "PLACE_AT",
    "PLACE_ON_OBJECT",
    "TIDY",
    "CLEAR_OBSTACLE",
    "PICK_AND_PLACE",
})
HANDOVER_ACTIONS: frozenset[str] = frozenset({"HANDOVER", "PICK_AND_HANDOVER"})
PRESS_ACTIONS: frozenset[str] = frozenset({"PRESS"})
PUSH_ACTIONS: frozenset[str] = frozenset({"PUSH_SLIDE"})


@dataclass(frozen=True)
class QualityThresholds:
    """SI thresholds for strict episode acceptance."""

    max_force_n: float = 50.0  # generous hard-spike ceiling (blocks collisions while allowing heavy/tactile grasps)
    sustained_force_n: float = 35.0  # 2-stage sustained force limit (ignored if time-series unavailable)
    sustained_duration_s: float = 0.25
    per_object_max_force_n: Mapping[str, float] = field(default_factory=dict)
    per_action_max_force_n: Mapping[str, float] = field(default_factory=dict)
    max_goal_xy_err_m: float = 0.060
    max_goal_z_err_m: float = 0.025
    max_tilt_deg: float = 25.0
    max_settle_speed_m_s: float = 0.030
    max_collateral_disp_m: float = 0.040
    max_handover_3d_err_m: float = 0.080
    min_grasp_width_m: float = 0.004  # real RG2 empty-close <= 4 mm guard
    max_grasp_width_m: float = 0.105
    rg2_empty_closed_rad: float = 0.76  # >= ~0.76 rad means jaws essentially closed empty (<= ~7 mm)
    min_release_delta_rad: float = 0.04  # jaws must open by >= 0.04 rad after last hold frame
    min_push_disp_m: float = 0.050
    min_direction_delta_m: float = 0.020
    check_instruction_direction: bool = True
    require_hold_event: bool = True


@dataclass(frozen=True)
class QualityVerdict:
    """Result of evaluating one episode against strict quality gates."""

    accepted: bool
    reasons: tuple[str, ...] = ()
    metrics: dict[str, float | bool | str] = field(default_factory=dict)

    @property
    def primary_reason(self) -> str:
        return self.reasons[0] if self.reasons else ""


@dataclass(frozen=True)
class EpisodeOutcomeInput:
    """Structured outcome metrics (optional GT fields populated only by offline sim harness)."""

    action: str
    status: str
    target_name: str = ""
    instruction: str = ""
    target_base_m: Optional[tuple[float, float, float]] = None
    goal_base_m: Optional[tuple[float, float, float]] = None
    target_after_m: Optional[tuple[float, float, float]] = None
    expected_rest_z_m: Optional[float] = None
    tilt_deg: Optional[float] = None
    final_speed_m_s: Optional[float] = None
    collateral_max_disp_m: Optional[float] = None
    final_grip_width_m: Optional[float] = None
    pre_release_tcp_m: Optional[tuple[float, float, float]] = None
    pre_release_holding: Optional[bool] = None
    pre_release_grip_width_m: Optional[float] = None
    pre_release_rg2_rad: Optional[float] = None
    release_delta_rg2_rad: Optional[float] = None
    holding_at_end: Optional[bool] = None
    peak_force_n: float = 0.0
    max_sustained_force_n: Optional[float] = None
    sustained_exceed_duration_s: float = 0.0
    xy_displacement_m: Optional[float] = None
    button_triggered: Optional[bool] = None
    error_code: str = ""


def _dist_xy(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def _dist_3d(a: Sequence[float], b: Sequence[float]) -> float:
    return math.sqrt(
        (float(a[0]) - float(b[0])) ** 2
        + (float(a[1]) - float(b[1])) ** 2
        + (float(a[2]) - float(b[2])) ** 2
    )


def _is_nonzero_xyz(vec: Optional[Sequence[float]]) -> bool:
    return vec is not None and len(vec) >= 3 and (abs(float(vec[0])) + abs(float(vec[1])) + abs(float(vec[2])) > 1e-6)


def check_instruction_goal_consistency(
    instruction: str,
    target_base_m: Optional[tuple[float, float, float]],
    goal_base_m: Optional[tuple[float, float, float]],
    *,
    min_delta_m: float = 0.020,
) -> tuple[bool, str]:
    """Verify natural-language direction words match `base_link` displacement (`+Y`=left, `-Y`=right)."""
    if not instruction or not _is_nonzero_xyz(target_base_m) or not _is_nonzero_xyz(goal_base_m):
        return True, ""
    text = instruction.lower()
    dy = float(goal_base_m[1]) - float(target_base_m[1])
    dxy = _dist_xy(goal_base_m, target_base_m)

    wants_left = bool(re.search(r"\bleft\b|왼쪽|좌측", text))
    wants_right = bool(re.search(r"\bright\b|오른쪽|우측", text))
    if wants_left and not wants_right and dy < min_delta_m:
        return False, f"INSTR_DIR_MISMATCH(left,dy={dy * 1000:.1f}mm)"
    if wants_right and not wants_left and dy > -min_delta_m:
        return False, f"INSTR_DIR_MISMATCH(right,dy={dy * 1000:.1f}mm)"
    if bool(re.search(r"\baside\b|치워|옆으로", text)) and dxy < min_delta_m:
        return False, f"INSTR_DIR_MISMATCH(aside,dxy={dxy * 1000:.1f}mm)"
    return True, ""


def compute_sustained_force_duration_s(
    timestamps_s: Sequence[float],
    force_norms_n: Sequence[float],
    threshold_n: float,
) -> tuple[float, float]:
    """Return `(longest_consecutive_exceed_s, peak_n)` above `threshold_n`."""
    if threshold_n <= 0.0 or len(force_norms_n) == 0:
        peak = float(max(force_norms_n)) if len(force_norms_n) else 0.0
        return 0.0, peak
    peak = float(max(force_norms_n))
    n = min(len(timestamps_s), len(force_norms_n))
    if n < 2:
        return 0.0, peak
    longest = 0.0
    run_start: Optional[float] = None
    for i in range(n):
        t = float(timestamps_s[i])
        if float(force_norms_n[i]) > float(threshold_n):
            if run_start is None:
                run_start = t
            elif t >= run_start:
                longest = max(longest, t - run_start)
        else:
            run_start = None
    return longest, peak


def resolve_force_limit_n(
    th: QualityThresholds,
    *,
    action: str,
    target_name: str = "",
) -> float:
    """Resolve hard-spike force limit: object override -> action override -> default `max_force_n`."""
    t_key = str(target_name).strip().lower()
    if t_key:
        for k, v in th.per_object_max_force_n.items():
            if str(k).strip().lower() == t_key:
                return float(v)
    a_key = str(action).strip().upper()
    for k, v in th.per_action_max_force_n.items():
        if str(k).strip().upper() == a_key:
            return float(v)
    return float(th.max_force_n)


def evaluate_episode_quality(
    outcome: EpisodeOutcomeInput,
    th: QualityThresholds = QualityThresholds(),
) -> QualityVerdict:
    """Evaluate one episode against strict Phase C quality gates."""
    reasons: list[str] = []
    metrics: dict[str, float | bool | str] = {"peak_force_n": round(float(outcome.peak_force_n), 3)}
    action = str(outcome.action).strip().upper()
    status = str(outcome.status).strip().upper()

    if status != "SUCCEEDED":
        suffix = f"({outcome.error_code})" if outcome.error_code else ""
        reasons.append(f"STATUS_{status}{suffix}")
    spike_limit_n = resolve_force_limit_n(th, action=action, target_name=outcome.target_name)
    metrics["force_limit_n"] = round(spike_limit_n, 2)
    if spike_limit_n > 0.0 and float(outcome.peak_force_n) > spike_limit_n:
        reasons.append(f"FORCE_EXCEEDED({outcome.peak_force_n:.1f}N>{spike_limit_n:.1f}N)")
    if (
        th.sustained_force_n > 0.0
        and th.sustained_duration_s > 0.0
        and float(outcome.sustained_exceed_duration_s) >= float(th.sustained_duration_s)
    ):
        metrics["sustained_exceed_duration_s"] = round(float(outcome.sustained_exceed_duration_s), 3)
        reasons.append(
            f"SUSTAINED_FORCE_EXCEEDED({outcome.sustained_exceed_duration_s:.2f}s>={th.sustained_duration_s:.2f}s@{th.sustained_force_n:.1f}N)"
        )

    if th.check_instruction_direction and action in PLACE_ACTIONS | PUSH_ACTIONS:
        ok_dir, dir_reason = check_instruction_goal_consistency(
            outcome.instruction,
            outcome.target_base_m,
            outcome.goal_base_m,
            min_delta_m=th.min_direction_delta_m,
        )
        metrics["direction_ok"] = ok_dir
        if not ok_dir:
            reasons.append(dir_reason)

    if action in PLACE_ACTIONS:
        if outcome.holding_at_end is True:
            reasons.append("STILL_HOLDING_AT_END")
        if outcome.final_grip_width_m is not None and outcome.final_grip_width_m <= th.min_grasp_width_m:
            reasons.append(f"NOT_RELEASED(width={outcome.final_grip_width_m * 1000:.1f}mm)")
        if outcome.release_delta_rg2_rad is not None and outcome.release_delta_rg2_rad < th.min_release_delta_rad:
            reasons.append(f"RELEASE_STROKE_TOO_SMALL({outcome.release_delta_rg2_rad:.3f}rad)")

        if outcome.target_after_m is not None and _is_nonzero_xyz(outcome.goal_base_m):
            xy_err = _dist_xy(outcome.target_after_m, outcome.goal_base_m)
            metrics["goal_xy_err_m"] = round(xy_err, 4)
            if xy_err > th.max_goal_xy_err_m:
                reasons.append(f"GOAL_XY_ERR({xy_err * 1000:.1f}mm>{th.max_goal_xy_err_m * 1000:.1f}mm)")
        if outcome.target_after_m is not None and outcome.expected_rest_z_m is not None:
            z_err = abs(float(outcome.target_after_m[2]) - float(outcome.expected_rest_z_m))
            metrics["goal_z_err_m"] = round(z_err, 4)
            if z_err > th.max_goal_z_err_m:
                reasons.append(f"GOAL_Z_ERR({z_err * 1000:.1f}mm>{th.max_goal_z_err_m * 1000:.1f}mm)")
        if outcome.tilt_deg is not None:
            metrics["tilt_deg"] = round(float(outcome.tilt_deg), 2)
            if abs(float(outcome.tilt_deg)) > th.max_tilt_deg:
                reasons.append(f"OBJECT_TILTED({outcome.tilt_deg:.1f}deg>{th.max_tilt_deg:.1f}deg)")
        if outcome.final_speed_m_s is not None:
            metrics["final_speed_m_s"] = round(float(outcome.final_speed_m_s), 4)
            if float(outcome.final_speed_m_s) > th.max_settle_speed_m_s:
                reasons.append(f"OBJECT_NOT_SETTLED({outcome.final_speed_m_s:.3f}m/s)")
        if outcome.collateral_max_disp_m is not None:
            metrics["collateral_max_disp_m"] = round(float(outcome.collateral_max_disp_m), 4)
            if float(outcome.collateral_max_disp_m) > th.max_collateral_disp_m:
                reasons.append(f"COLLATERAL_MOVED({outcome.collateral_max_disp_m * 1000:.1f}mm)")
        if th.require_hold_event and outcome.pre_release_holding is False:
            reasons.append("NO_GRASP_HOLD_RECORDED")

    elif action in HANDOVER_ACTIONS:
        if outcome.pre_release_holding is not True:
            reasons.append("HANDOVER_NO_GRASP_RETAINED")
        if outcome.pre_release_grip_width_m is not None:
            w = float(outcome.pre_release_grip_width_m)
            metrics["pre_release_grip_width_m"] = round(w, 4)
            if w <= th.min_grasp_width_m or w >= th.max_grasp_width_m:
                reasons.append(f"HANDOVER_BAD_GRASP_WIDTH({w * 1000:.1f}mm)")
        if outcome.pre_release_rg2_rad is not None:
            q = float(outcome.pre_release_rg2_rad)
            metrics["pre_release_rg2_rad"] = round(q, 4)
            if q >= th.rg2_empty_closed_rad:
                reasons.append(f"HANDOVER_EMPTY_CLOSED_RG2({q:.3f}rad)")
        if outcome.pre_release_tcp_m is not None and _is_nonzero_xyz(outcome.goal_base_m):
            err3d = _dist_3d(outcome.pre_release_tcp_m, outcome.goal_base_m)
            metrics["handover_3d_err_m"] = round(err3d, 4)
            if err3d > th.max_handover_3d_err_m:
                reasons.append(f"HANDOVER_3D_ERR({err3d * 1000:.1f}mm>{th.max_handover_3d_err_m * 1000:.1f}mm)")
        elif _is_nonzero_xyz(outcome.goal_base_m):
            reasons.append("HANDOVER_MISSING_PRE_RELEASE_TCP")

    elif action in PRESS_ACTIONS:
        if outcome.button_triggered is False:
            reasons.append("PRESS_BUTTON_NOT_TRIGGERED")

    elif action in PUSH_ACTIONS:
        if outcome.xy_displacement_m is not None and outcome.xy_displacement_m < th.min_push_disp_m:
            reasons.append(f"PUSH_DISP_TOO_SMALL({outcome.xy_displacement_m * 1000:.1f}mm)")
        if outcome.target_after_m is not None and _is_nonzero_xyz(outcome.goal_base_m):
            xy_err = _dist_xy(outcome.target_after_m, outcome.goal_base_m)
            metrics["goal_xy_err_m"] = round(xy_err, 4)
            if xy_err > th.max_goal_xy_err_m:
                reasons.append(f"GOAL_XY_ERR({xy_err * 1000:.1f}mm>{th.max_goal_xy_err_m * 1000:.1f}mm)")

    return QualityVerdict(accepted=not reasons, reasons=tuple(reasons), metrics=metrics)


def extract_sensor_outcome(
    *,
    action: str,
    status: str,
    error_code: str,
    instruction: str,
    target_base_m: tuple[float, float, float],
    goal_base_m: tuple[float, float, float],
    state: np.ndarray,
    tcp_pose: np.ndarray,
    holding: np.ndarray,
    peak_force_n: float,
    target_name: str = "",
    ext_force: Optional[np.ndarray] = None,
    timestamps_s: Optional[np.ndarray] = None,
    sustained_threshold_n: float = 35.0,
    phase_index: Optional[np.ndarray] = None,
    phase_vocab: Sequence[str] = (),
) -> EpisodeOutcomeInput:
    """Build `EpisodeOutcomeInput` strictly from real-sensor MCAP streams (zero sim GT).

    `cobot2_control` clears `holding_object` only when the `RELEASE` phase finishes opening the
    RG2 jaws, so the true pre-release anchor is the last `holding=True` frame strictly before
    `phase == "RELEASE"` (falling back to the last `holding=True` frame if no `RELEASE` exists).
    """
    has_hold = bool(holding.size > 0 and np.any(holding))
    pre_tcp: Optional[tuple[float, float, float]] = None
    pre_rg2: Optional[float] = None
    release_delta: Optional[float] = None
    hold_end: Optional[bool] = bool(holding[-1]) if holding.size > 0 else None

    if has_hold:
        hold_idxs = np.where(holding)[0]
        anchor_i = int(hold_idxs[-1])
        if phase_index is not None and len(phase_vocab) > 0 and phase_index.shape[0] == holding.shape[0]:
            vocab_u = [str(v).strip().upper() for v in phase_vocab]
            if "RELEASE" in vocab_u:
                rel_id = vocab_u.index("RELEASE")
                pre_rel_holds = [int(i) for i in hold_idxs if int(phase_index[i]) != rel_id and int(i) < int(np.where(phase_index == rel_id)[0][0])] if np.any(phase_index == rel_id) else []
                if pre_rel_holds:
                    anchor_i = pre_rel_holds[-1]
        if tcp_pose.shape[0] > anchor_i and tcp_pose.shape[1] >= 3:
            p = tcp_pose[anchor_i, :3]
            if np.all(np.isfinite(p)):
                pre_tcp = (float(p[0]), float(p[1]), float(p[2]))
        if state.shape[0] > anchor_i and state.shape[1] >= 7:
            pre_rg2 = float(state[anchor_i, 6])
            if anchor_i + 1 < state.shape[0]:
                # Opening RG2 decreases finger_joint [rad] (0.85 closed -> -0.45 open)
                min_after = float(np.min(state[anchor_i + 1 :, 6]))
                release_delta = pre_rg2 - min_after
            else:
                release_delta = 0.0

    sustained_dur_s = 0.0
    if ext_force is not None and timestamps_s is not None and ext_force.shape[0] >= 2 and ext_force.shape[1] >= 3:
        norms = np.linalg.norm(ext_force[:, :3], axis=1).tolist()
        sustained_dur_s, _ = compute_sustained_force_duration_s(timestamps_s.tolist(), norms, sustained_threshold_n)

    return EpisodeOutcomeInput(
        action=action,
        status=status,
        target_name=target_name,
        error_code=error_code,
        instruction=instruction,
        target_base_m=target_base_m,
        goal_base_m=goal_base_m,
        pre_release_tcp_m=pre_tcp,
        pre_release_holding=has_hold,
        pre_release_rg2_rad=pre_rg2,
        release_delta_rg2_rad=release_delta,
        holding_at_end=hold_end,
        peak_force_n=float(peak_force_n),
        sustained_exceed_duration_s=sustained_dur_s,
    )


class BucketQuotaTracker:
    """Tracks `(action, object_name, grasp_style)` attempt/save counts against per-bucket targets."""

    def __init__(
        self,
        *,
        default_target: int = 0,
        per_bucket_targets: Optional[Mapping[tuple[str, str, str], int]] = None,
    ) -> None:
        self.default_target = max(0, int(default_target))
        self.per_bucket_targets: dict[tuple[str, str, str], int] = {
            (str(k[0]).upper(), str(k[1]), str(k[2])): max(0, int(v))
            for k, v in (per_bucket_targets or {}).items()
        }
        self.saved: Counter[tuple[str, str, str]] = Counter()
        self.attempts: Counter[tuple[str, str, str]] = Counter()
        self.drop_reasons: Counter[str] = Counter()

    @staticmethod
    def key(action: str, target_name: str, grasp_style: str = "unspecified") -> tuple[str, str, str]:
        return (
            str(action).strip().upper() or "UNKNOWN",
            str(target_name).strip() or "object",
            str(grasp_style).strip().lower() or "unspecified",
        )

    def target_for(self, bucket: tuple[str, str, str]) -> int:
        if bucket in self.per_bucket_targets:
            return self.per_bucket_targets[bucket]
        return self.default_target

    def is_full(self, bucket: tuple[str, str, str]) -> bool:
        tgt = self.target_for(bucket)
        return tgt > 0 and self.saved[bucket] >= tgt

    def remaining_for(self, bucket: tuple[str, str, str]) -> Optional[int]:
        tgt = self.target_for(bucket)
        if tgt <= 0:
            return None
        return max(0, tgt - self.saved[bucket])

    def record(self, bucket: tuple[str, str, str], *, accepted: bool, drop_reason: str = "") -> bool:
        """Record one episode attempt; returns False if skipped because the bucket quota is full."""
        self.attempts[bucket] += 1
        if not accepted:
            self.drop_reasons[drop_reason or "REJECTED"] += 1
            return False
        if self.is_full(bucket):
            self.drop_reasons["QUOTA_FULL"] += 1
            return False
        self.saved[bucket] += 1
        return True

    def next_underrepresented(self, candidates: Sequence[tuple[str, str, str]]) -> Optional[tuple[str, str, str]]:
        """Return candidate with the fewest saved episodes among non-full buckets."""
        open_cands = [c for c in candidates if not self.is_full(c)]
        if not open_cands:
            return None
        return min(open_cands, key=lambda c: (self.saved[c], self.attempts[c], c))

    def summary_dict(self) -> dict[str, Any]:
        all_keys = sorted(set(self.attempts.keys()) | set(self.saved.keys()) | set(self.per_bucket_targets.keys()))
        buckets = []
        for k in all_keys:
            tgt = self.target_for(k)
            buckets.append({
                "action": k[0],
                "target": k[1],
                "style": k[2],
                "saved": int(self.saved[k]),
                "attempts": int(self.attempts[k]),
                "quota": tgt if tgt > 0 else None,
            })
        return {
            "default_target": self.default_target if self.default_target > 0 else None,
            "total_saved": int(sum(self.saved.values())),
            "total_attempts": int(sum(self.attempts.values())),
            "buckets": buckets,
            "drop_reasons": dict(sorted(self.drop_reasons.items())),
        }
