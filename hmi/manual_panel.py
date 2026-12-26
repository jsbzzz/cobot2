"""수동 카테시안 조그 · 관절 조그 · 임의 좌표 직접 이동 · RG2 폭 제어 패널."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import List

from hmi.ros_bridge import HmiRosBridge


class ManualControlPanel(ttk.Frame):
    """`task_executor_node`의 `/cobot2/manual_command`로 안전 경계 아래 수동 조작 수행."""

    def __init__(self, parent, bridge: HmiRosBridge) -> None:
        super().__init__(parent, padding=6)
        self.bridge = bridge

        # 1) 현재 포즈 · 관절 실시간 텔레메트리 표시
        tel = ttk.LabelFrame(self, text="현재 로봇 상태 (/cobot2/telemetry)", padding=6)
        tel.pack(fill="x", pady=(0, 6))
        self.lbl_tcp = ttk.Label(tel, text="TCP (mm,°): 수신 대기 중...", font=("Monospace", 9))
        self.lbl_tcp.pack(anchor="w")
        self.lbl_jnt = ttk.Label(tel, text="Joints (°): 수신 대기 중...", font=("Monospace", 9))
        self.lbl_jnt.pack(anchor="w")
        self.lbl_rg2 = ttk.Label(tel, text="RG2: -- mm | holding=--", font=("Monospace", 9))
        self.lbl_rg2.pack(anchor="w")

        # 2) 카테시안 조그 (±X/Y/Z/Rx/Ry/Rz)
        cjog = ttk.LabelFrame(self, text="카테시안 수동 조그 (MoveL 상대 이동)", padding=6)
        cjog.pack(fill="x", pady=(0, 6))

        step_bar = ttk.Frame(cjog)
        step_bar.pack(fill="x", pady=(0, 4))
        ttk.Label(step_bar, text="선형 스텝(mm):").pack(side="left")
        self.lin_step = tk.DoubleVar(value=20.0)
        for v in (1.0, 5.0, 20.0, 50.0):
            ttk.Radiobutton(step_bar, text=f"{v:.0f}", value=v, variable=self.lin_step).pack(side="left", padx=2)
        ttk.Label(step_bar, text="회전(°):").pack(side="left", padx=(8, 0))
        self.rot_step = tk.DoubleVar(value=5.0)
        for v in (1.0, 5.0, 15.0):
            ttk.Radiobutton(step_bar, text=f"{v:.0f}", value=v, variable=self.rot_step).pack(side="left", padx=2)

        grid_c = ttk.Frame(cjog)
        grid_c.pack(fill="x")
        axes = [("X", 0, False), ("Y", 1, False), ("Z", 2, False), ("Rx", 3, True), ("Ry", 4, True), ("Rz", 5, True)]
        for r, (name, idx, is_rot) in enumerate(axes):
            col_off = 0 if r < 3 else 3
            row_i = r % 3
            ttk.Label(grid_c, text=name, width=3).grid(row=row_i, column=col_off, padx=2, pady=2)
            ttk.Button(
                grid_c, text=f"-{name}", width=6,
                command=lambda i=idx, rot=is_rot: self._jog_pose(i, -1.0, rot),
            ).grid(row=row_i, column=col_off + 1, padx=2, pady=2)
            ttk.Button(
                grid_c, text=f"+{name}", width=6,
                command=lambda i=idx, rot=is_rot: self._jog_pose(i, +1.0, rot),
            ).grid(row=row_i, column=col_off + 2, padx=2, pady=2)

        # 3) 관절 조그 (±J1..J6)
        jjog = ttk.LabelFrame(self, text="관절 수동 조그 (MoveJ 상대 이동)", padding=6)
        jjog.pack(fill="x", pady=(0, 6))
        j_bar = ttk.Frame(jjog)
        j_bar.pack(fill="x", pady=(0, 4))
        ttk.Label(j_bar, text="관절 스텝(°):").pack(side="left")
        self.jnt_step = tk.DoubleVar(value=5.0)
        for v in (1.0, 5.0, 15.0):
            ttk.Radiobutton(j_bar, text=f"{v:.0f}", value=v, variable=self.jnt_step).pack(side="left", padx=3)

        grid_j = ttk.Frame(jjog)
        grid_j.pack(fill="x")
        for i in range(6):
            col_off = 0 if i < 3 else 3
            row_i = i % 3
            ttk.Label(grid_j, text=f"J{i+1}", width=3).grid(row=row_i, column=col_off, padx=2, pady=2)
            ttk.Button(
                grid_j, text=f"-J{i+1}", width=6,
                command=lambda idx=i: self._jog_joint(idx, -1.0),
            ).grid(row=row_i, column=col_off + 1, padx=2, pady=2)
            ttk.Button(
                grid_j, text=f"+J{i+1}", width=6,
                command=lambda idx=i: self._jog_joint(idx, +1.0),
            ).grid(row=row_i, column=col_off + 2, padx=2, pady=2)

        # 4) 임의 절대 좌표 직접 이동
        abs_f = ttk.LabelFrame(self, text="임의 좌표 직접 이동 [X, Y, Z, Rx, Ry, Rz]", padding=6)
        abs_f.pack(fill="x", pady=(0, 6))

        self.pose_vars: List[tk.DoubleVar] = [
            tk.DoubleVar(value=v) for v in (380.0, 0.0, 260.0, 45.0, 180.0, 45.0)
        ]
        p_row = ttk.Frame(abs_f)
        p_row.pack(fill="x", pady=(0, 4))
        for name, var in zip(("X", "Y", "Z", "Rx", "Ry", "Rz"), self.pose_vars):
            ttk.Label(p_row, text=name).pack(side="left", padx=(2, 1))
            ttk.Entry(p_row, textvariable=var, width=6).pack(side="left", padx=(0, 2))

        p_btns = ttk.Frame(abs_f)
        p_btns.pack(fill="x")
        ttk.Button(p_btns, text="현재 포즈 불러오기", command=self._fill_current_pose).pack(side="left", padx=2)
        ttk.Button(p_btns, text="좌표 이동 (MoveL)", command=self._move_abs_pose).pack(side="left", padx=2)
        ttk.Button(p_btns, text="홈/관찰 자세", command=self._move_lookout).pack(side="left", padx=2)
        self.ignore_bounds = tk.BooleanVar(value=False)
        ttk.Checkbutton(p_btns, text="작업경계 무시(주의)", variable=self.ignore_bounds).pack(side="right", padx=2)

        # 5) RG2 그리퍼 수동 제어
        gf = ttk.LabelFrame(self, text="RG2 그리퍼 수동 제어 (/onrobot/gripper_cmd)", padding=6)
        gf.pack(fill="x")
        self.grip_w = tk.DoubleVar(value=110.0)
        g_row = ttk.Frame(gf)
        g_row.pack(fill="x")
        ttk.Scale(g_row, from_=0.0, to=110.0, variable=self.grip_w, orient="horizontal").pack(side="left", fill="x", expand=True, padx=4)
        self.lbl_gw = ttk.Label(g_row, text="110 mm", width=8)
        self.lbl_gw.pack(side="left")
        ttk.Button(g_row, text="이동", width=6, command=lambda: self._move_grip(float(self.grip_w.get()))).pack(side="left", padx=2)
        ttk.Button(g_row, text="열기", width=5, command=lambda: self._move_grip(110.0)).pack(side="left", padx=2)
        ttk.Button(g_row, text="닫기", width=5, command=lambda: self._move_grip(0.0)).pack(side="left", padx=2)

    def _jog_pose(self, axis: int, sign: float, is_rot: bool) -> None:
        step = float(self.rot_step.get() if is_rot else self.lin_step.get()) * sign
        delta = [0.0] * 6
        delta[axis] = step
        self.bridge.send_manual_command(
            {"kind": "jog_pose", "delta_mm": delta, "ignore_bounds": bool(self.ignore_bounds.get())}
        )

    def _jog_joint(self, idx: int, sign: float) -> None:
        delta = [0.0] * 6
        delta[idx] = float(self.jnt_step.get()) * sign
        self.bridge.send_manual_command({"kind": "jog_joint", "delta_deg": delta})

    def _fill_current_pose(self) -> None:
        with self.bridge.lock:
            pose = self.bridge.latest_telemetry.get("tcp_pose_mm")
        if not pose or len(pose) < 6:
            self.bridge.log("WARN", "아직 TCP 포즈 텔레메트리가 수신되지 않았습니다.")
            return
        for i in range(6):
            self.pose_vars[i].set(round(float(pose[i]), 1))

    def _move_abs_pose(self) -> None:
        try:
            goal = [float(v.get()) for v in self.pose_vars]
        except Exception as exc:
            self.bridge.log("ERROR", f"좌표 입력 오류: {exc}")
            return
        self.bridge.send_manual_command(
            {"kind": "move_pose", "pose_mm": goal, "ignore_bounds": bool(self.ignore_bounds.get())}
        )

    def _move_lookout(self) -> None:
        self.bridge.send_task_command(
            {"task_id": self.bridge.next_id("lookout"), "action": "RETURN_LOOKOUT"}
        )
        self.bridge.log("MANUAL", "홈/관찰 자세(RETURN_LOOKOUT) 이동 요청")

    def _move_grip(self, width_mm: float) -> None:
        self.grip_w.set(round(width_mm, 1))
        self.bridge.send_manual_command({"kind": "move_gripper", "width_mm": float(width_mm)})

    def refresh(self) -> None:
        self.lbl_gw.configure(text=f"{self.grip_w.get():5.1f}mm")
        with self.bridge.lock:
            tel = dict(self.bridge.latest_telemetry)
        if not tel:
            return
        p = tel.get("tcp_pose_mm")
        j = tel.get("joints_deg")
        w = tel.get("rg2_width_mm")
        h = tel.get("rg2_holding")
        if p:
            self.lbl_tcp.configure(
                text=f"TCP: X={p[0]:6.1f} Y={p[1]:6.1f} Z={p[2]:6.1f} | R=({p[3]:5.1f},{p[4]:5.1f},{p[5]:5.1f})"
            )
        if j:
            self.lbl_jnt.configure(
                text=f"JNT: [{j[0]:5.1f}, {j[1]:5.1f}, {j[2]:5.1f}, {j[3]:5.1f}, {j[4]:5.1f}, {j[5]:5.1f}]°"
            )
        w_txt = f"{w:.1f} mm" if w is not None else "--"
        self.lbl_rg2.configure(
            text=f"RG2: {w_txt} | holding={h} | phase={tel.get('active_phase')} | state={tel.get('robot_state')}"
        )
