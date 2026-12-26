"""카메라 · 파지축 오버레이 · 클릭/드래그 축 지정 · 클릭 상공 이동 · 수동 타깃 입력 패널."""

from __future__ import annotations

import math
import time
import tkinter as tk
from tkinter import ttk
from typing import Optional, Tuple

from PIL import Image as PilImage, ImageTk

from .ros_bridge import HmiRosBridge
from cobot2_control.robot_tasks import GraspTarget


class CameraGraspPanel(ttk.LabelFrame):
    """클릭/드래그 기반 파지점·축 지정, 2차 목표 선택, 클릭 상공 이동 및 수동 타깃 편집."""

    def __init__(self, parent, bridge: HmiRosBridge) -> None:
        super().__init__(parent, text="가상/실기 D435i 영상 · 파지점·축 지정 (GT 0%)", padding=6)
        self.bridge = bridge
        self._photo = None
        self._img_w = 640
        self._img_h = 480
        self._drag_start: Optional[Tuple[int, int]] = None
        self._drag_line_id: Optional[int] = None

        # 상단 모드 선택 바
        bar1 = ttk.Frame(self)
        bar1.pack(fill="x", pady=(0, 4))

        ttk.Label(bar1, text="화면:").pack(side="left")
        self.view_mode = tk.StringVar(value="grasp_overlay")
        for text, val in (("파지축 오버레이", "grasp_overlay"), ("원본 RGB", "rgb"), ("원격 Seg", "seg")):
            ttk.Radiobutton(bar1, text=text, value=val, variable=self.view_mode).pack(side="left", padx=3)

        self.lbl_fps = ttk.Label(bar1, text="RGB 0.0Hz", foreground="#495057")
        self.lbl_fps.pack(side="right", padx=4)

        bar2 = ttk.Frame(self)
        bar2.pack(fill="x", pady=(0, 4))
        ttk.Label(bar2, text="좌클릭 동작:").pack(side="left")
        self.click_mode = tk.StringVar(value="pick")
        ttk.Radiobutton(bar2, text="파지점(드래그=축)", value="pick", variable=self.click_mode).pack(side="left", padx=3)
        ttk.Radiobutton(bar2, text="2차/목표지점", value="dest", variable=self.click_mode).pack(side="left", padx=3)
        ttk.Radiobutton(bar2, text="클릭 상공 이동", value="move_above", variable=self.click_mode).pack(side="left", padx=3)

        self.pin_center_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar2, text="클릭=중심", variable=self.pin_center_var).pack(side="left", padx=2)
        self.drag_span_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar2, text="드래그=양쪽손가락(폭+축)", variable=self.drag_span_var).pack(side="left", padx=2)

        ttk.Label(bar2, text="상공(mm):").pack(side="right")
        self.clearance_var = tk.DoubleVar(value=90.0)
        ttk.Spinbox(bar2, from_=30, to=250, increment=10, width=5, textvariable=self.clearance_var).pack(side="right", padx=2)

        # 카메라 캔버스 (640x480)
        self.canvas = tk.Canvas(
            self, width=640, height=480, bg="#181a1f", cursor="crosshair",
            highlightthickness=1, highlightbackground="#495057",
        )
        self.canvas.pack()
        self._img_item = self.canvas.create_image(0, 0, anchor="nw")
        self.canvas.bind("<ButtonPress-1>", self._on_left_press)
        self.canvas.bind("<B1-Motion>", self._on_left_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_left_release)
        self.canvas.bind("<ButtonPress-3>", self._on_right_click)

        # 타깃 상태 표시줄
        self.lbl_primary = ttk.Label(self, text="주 타깃: 없음 (관찰자세 이동 후 물체 클릭 또는 드래그)", foreground="#0b7285")
        self.lbl_primary.pack(fill="x", pady=(4, 1))
        self.lbl_secondary = ttk.Label(self, text="2차/목표 지점: 없음 (우클릭으로 임의 배치/받침대 3D 지점 지정)", foreground="#5c7cfa")
        self.lbl_secondary.pack(fill="x", pady=(0, 4))

        # 수동 타깃(중심·축·폭·높이·집기 Z) 직접 편집 바 — 라벨 비워두면 기본 'object'(라벨 룰 미강제)
        man = ttk.LabelFrame(self, text="파지점 · 축 · 폭 · 집기높이(Zg) 수동 직접 지정 / 수정", padding=4)
        man.pack(fill="x")

        row_a = ttk.Frame(man)
        row_a.pack(fill="x", pady=1)
        self.ent_label = tk.StringVar(value="")
        self.ent_x = tk.DoubleVar(value=370.0)
        self.ent_y = tk.DoubleVar(value=85.0)
        self.ent_z = tk.DoubleVar(value=190.0)
        self.ent_w = tk.DoubleVar(value=55.0)
        self.ent_h = tk.DoubleVar(value=90.0)
        self.ent_yaw = tk.DoubleVar(value=0.0)
        self.ent_zg = tk.StringVar(value="")  # 비워두면 자동(top - grip_depth), 숫자 입력 시 해당 Z(mm) 직접 파지

        for lbl, var, w in (
            ("라벨(선택)", self.ent_label, 8),
            ("X", self.ent_x, 5),
            ("Y", self.ent_y, 5),
            ("Z윗면", self.ent_z, 5),
            ("폭W", self.ent_w, 5),
            ("높이H", self.ent_h, 5),
            ("축Yaw°", self.ent_yaw, 5),
            ("집기Zg", self.ent_zg, 5),
        ):
            ttk.Label(row_a, text=lbl).pack(side="left", padx=(2, 1))
            ttk.Entry(row_a, textvariable=var, width=w).pack(side="left", padx=(0, 2))

        row_b = ttk.Frame(man)
        row_b.pack(fill="x", pady=(3, 0))
        self.lock_manual_w_z = tk.BooleanVar(value=False)
        ttk.Checkbutton(row_b, text="클릭/드래그 시 수동 폭W·집기Zg 우선", variable=self.lock_manual_w_z).pack(side="left", padx=2)
        ttk.Button(row_b, text="추정값 불러오기", command=self._load_current_target).pack(side="left", padx=2)
        ttk.Button(row_b, text="수동 주 타깃 적용", command=self._apply_manual_primary).pack(side="left", padx=2)
        ttk.Button(row_b, text="2차 적용", command=self._apply_manual_secondary).pack(side="left", padx=2)
        ttk.Button(row_b, text="초기화", command=self._clear_targets).pack(side="right", padx=2)

    def _clamp_uv(self, x: int, y: int) -> Tuple[int, int]:
        return max(0, min(self._img_w - 1, int(x))), max(0, min(self._img_h - 1, int(y)))

    def _on_left_press(self, ev) -> None:
        u, v = self._clamp_uv(ev.x, ev.y)
        self._drag_start = (u, v)
        if self._drag_line_id is not None:
            self.canvas.delete(self._drag_line_id)
            self._drag_line_id = None

    def _on_left_drag(self, ev) -> None:
        if self._drag_start is None or self.click_mode.get() != "pick":
            return
        u2, v2 = self._clamp_uv(ev.x, ev.y)
        u1, v1 = self._drag_start
        if self._drag_line_id is not None:
            self.canvas.delete(self._drag_line_id)
        self._drag_line_id = self.canvas.create_line(
            u1, v1, u2, v2, fill="#ffa94d", width=3, arrow=tk.LAST
        )

    def _on_left_release(self, ev) -> None:
        if self._drag_start is None:
            return
        u1, v1 = self._drag_start
        u2, v2 = self._clamp_uv(ev.x, ev.y)
        self._drag_start = None
        if self._drag_line_id is not None:
            self.canvas.delete(self._drag_line_id)
            self._drag_line_id = None

        mode = self.click_mode.get()
        label = self.ent_label.get().strip() or "object"

        if mode == "dest":
            self.bridge.send_grasp_click(u1, v1, slot="secondary", label=label, pin_click_center=True)
            self.bridge.log("PERCEPT", f"2차/목표 지점 클릭 요청: ({u1}, {v1})")
            return

        if mode == "move_above":
            clearance = float(self.clearance_var.get())
            self.bridge.log("MANUAL", f"클릭 지점({u1}, {v1}) 3D 역투영 후 상공 +{clearance:.0f} mm 이동 요청...")

            def _on_pt(res: dict) -> None:
                if not res.get("ok") or not res.get("base_mm"):
                    self.bridge.log("ERROR", f"클릭 지점({u1},{v1}) 3D 깊이 역투영 실패")
                    return
                base_mm = res["base_mm"]
                self.bridge.log("MANUAL", f"클릭 3D 좌표 base={base_mm} -> 상공 +{clearance:.0f} mm 이동")
                self.bridge.send_manual_command(
                    {
                        "kind": "move_above_point",
                        "base_mm": base_mm,
                        "clearance_mm": clearance,
                        "yaw_deg": float(self.ent_yaw.get()),
                    }
                )

            self.bridge.query_pixel_3d(u1, v1, _on_pt)
            return

        # 기본 mode == "pick" (12 px 이상 드래그 시 중심+축+폭 직접 지정, 수동 고정 체크 시 입력 W·Zg 우선!)
        drag_uv = (u2, v2) if math.hypot(u2 - u1, v2 - v1) >= 12.0 else None
        drag_span = bool(self.drag_span_var.get())
        pin = bool(self.pin_center_var.get()) or (drag_uv is not None and not drag_span)
        ov_w = None
        ov_zg = None
        zg_raw = self.ent_zg.get().strip()
        if zg_raw:
            try:
                ov_zg = float(zg_raw)
            except ValueError:
                self.bridge.log("WARN", f"집기Zg 값이 숫자가 아닙니다: {zg_raw!r}")
        if self.lock_manual_w_z.get():
            try:
                ov_w = float(self.ent_w.get())
            except Exception:
                pass
        self.bridge.send_grasp_click(
            u1,
            v1,
            slot="primary",
            label=label,
            drag_uv=drag_uv,
            drag_defines_span=drag_span,
            override_width_mm=ov_w,
            override_grasp_z_mm=ov_zg,
            pin_click_center=pin,
        )
        if drag_uv is not None:
            mode_txt = "양쪽손가락(중심+축+폭)" if (drag_span and ov_w is None) else "수동 축+폭"
            self.bridge.log("PERCEPT", f"수동 드래그 요청[{mode_txt}]: ({u1},{v1}) -> ({u2},{v2})")
        else:
            self.bridge.log("PERCEPT", f"파지점 클릭 요청: ({u1},{v1}) label='{label}'")

    def _on_right_click(self, ev) -> None:
        u, v = self._clamp_uv(ev.x, ev.y)
        self.bridge.send_grasp_click(u, v, slot="secondary", label="place_spot", pin_click_center=True)
        self.bridge.log("PERCEPT", f"우클릭 2차/목표 지점 요청: ({u}, {v})")

    def _load_current_target(self) -> None:
        with self.bridge.lock:
            t = self.bridge.primary_target
        if t is None or not t.base_mm:
            self.bridge.log("WARN", "불러올 주 타깃 추정값이 없습니다.")
            return
        self.ent_label.set("" if t.name in ("object", "unknown") else t.name)
        self.ent_x.set(round(t.base_mm[0], 1))
        self.ent_y.set(round(t.base_mm[1], 1))
        self.ent_z.set(round(t.base_mm[2], 1))
        self.ent_w.set(round(t.width_mm, 1))
        self.ent_h.set(round(t.height_mm, 1))
        self.ent_yaw.set(round(t.angle_deg, 1))
        self.ent_zg.set("" if t.grasp_z_mm is None else f"{t.grasp_z_mm:.1f}")

    def _build_manual_target(self) -> Optional[GraspTarget]:
        try:
            x, y, z = float(self.ent_x.get()), float(self.ent_y.get()), float(self.ent_z.get())
            w, h, yaw = float(self.ent_w.get()), float(self.ent_h.get()), float(self.ent_yaw.get())
            zg_s = self.ent_zg.get().strip()
            zg = float(zg_s) if zg_s else None
        except Exception as exc:
            self.bridge.log("ERROR", f"수동 타깃 숫자 입력 오류: {exc}")
            return None
        return GraspTarget(
            grasp_ok=True,
            name=self.ent_label.get().strip() or "object",
            stamp=time.time(),
            base_mm=[x, y, z],
            width_mm=w,
            height_mm=h,
            angle_deg=yaw,
            side_mm=0.0,
            score=100.0,
            source="manual_hmi",
            grasp_z_mm=zg,
        )

    def _apply_manual_primary(self) -> None:
        gt = self._build_manual_target()
        if gt is not None:
            self.bridge.send_manual_target(gt, slot="primary")
            self.bridge.log("PERCEPT", f"수동 주 타깃 적용: {gt.name} base={gt.base_mm} W={gt.width_mm} yaw={gt.angle_deg}°")

    def _apply_manual_secondary(self) -> None:
        gt = self._build_manual_target()
        if gt is not None:
            self.bridge.send_manual_target(gt, slot="secondary")
            self.bridge.log("PERCEPT", f"수동 2차 목표 적용: {gt.name} base={gt.base_mm}")

    def _clear_targets(self) -> None:
        self.bridge._pub_json(self.bridge.grasp_req_pub, {"kind": "clear"})
        with self.bridge.lock:
            self.bridge.primary_target = None
            self.bridge.secondary_target = None
        self.bridge.log("INFO", "선택된 타깃 및 오버레이를 초기화했습니다.")

    def refresh(self) -> None:
        vm = self.view_mode.get()
        with self.bridge.lock:
            if vm == "grasp_overlay":
                img = self.bridge.latest_grasp_overlay if self.bridge.latest_grasp_overlay is not None else self.bridge.latest_rgb
            elif vm == "seg":
                img = self.bridge.latest_seg_overlay if self.bridge.latest_seg_overlay is not None else self.bridge.latest_rgb
            else:
                img = self.bridge.latest_rgb
            t1 = self.bridge.primary_target
            t2 = self.bridge.secondary_target

        fps_rgb, fps_ov = self.bridge.get_camera_fps()
        self.lbl_fps.configure(text=f"RGB {fps_rgb:.1f}Hz | Overlay {fps_ov:.1f}Hz")

        if img is not None:
            h, w = img.shape[:2]
            self._img_w, self._img_h = w, h
            pil = PilImage.fromarray(img)
            if (w, h) != (640, 480):
                pil = pil.resize((640, 480))
                self._img_w, self._img_h = 640, 480
            self._photo = ImageTk.PhotoImage(pil)
            self.canvas.itemconfigure(self._img_item, image=self._photo)

        if t1 is not None:
            zg_txt = f" Zg={t1.grasp_z_mm:.0f}" if t1.grasp_z_mm is not None else ""
            self.lbl_primary.configure(
                text=f"주 타깃 [{t1.source}] {t1.name} | ok={t1.grasp_ok} | "
                f"base={t1.base_mm}{zg_txt} | W={t1.width_mm} H={t1.height_mm} yaw={t1.angle_deg:+.1f}° side={t1.side_mm}mm"
            )
        else:
            self.lbl_primary.configure(text="주 타깃: 없음 (관찰자세 이동 후 물체 클릭/드래그 또는 수동 입력)")

        if t2 is not None:
            self.lbl_secondary.configure(
                text=f"2차/목표 [{t2.source}] {t2.name} | base={t2.base_mm} H={t2.height_mm}mm"
            )
        else:
            self.lbl_secondary.configure(text="2차/목표 지점: 없음 (우클릭으로 임의 배치·받침대 지점 지정)")
