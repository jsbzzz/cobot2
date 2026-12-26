#!/usr/bin/env python3
"""cobot2 모듈형 운영 · 디버그 HMI 콘솔 (로컬 노트북 / 원격 PC 공통).

하드웨어나 드라이버를 직접 import하지 않고 표준 ROS 2 토픽·서비스로만 통신합니다:
  - 인식 노드: `grasp_estimator_node.py` (`/cobot2/grasp_request` ↔ `/selected_object`, `/cobot2/grasp_overlay`)
  - 실행 노드: `task_executor_node.py` (`/cobot2/task_command`, `/cobot2/manual_command`,
                                      `/cobot2/runtime_config_cmd`, `/cobot2/telemetry`)
  - 외력 스트림: `/rt_topic/external_tcp_force` (실시간 스크롤 차트 + 안전 임계선)

사용 예:
  # 1) Gazebo(launch_cobot2_gazebo.py) 또는 실기 브링업+노드 실행 상태에서 기동
  python3 cobot2_hmi.py

  # 2) 별도 PC에서 실행 시 (동일 ROS_DOMAIN_ID + 네트워크 DDS)
  python3 cobot2_hmi.py --rgb-topic /camera/color/image_raw
"""

from __future__ import annotations

import argparse
import tkinter as tk
from tkinter import ttk

from hmi.camera_panel import CameraGraspPanel
from hmi.force_panel import ForceMonitorPanel
from hmi.log_panel import StructuredLogPanel
from hmi.manual_panel import ManualControlPanel
from hmi.ros_bridge import HmiRosBridge
from hmi.task_config_panel import TaskAndConfigPanel


def run_hmi(
    *,
    rgb_topic: str = "/camera/color/image_raw",
    grasp_overlay_topic: str = "/cobot2/grasp_overlay",
    seg_overlay_topic: str = "/seg/overlay",
) -> None:
    bridge = HmiRosBridge(
        rgb_topic=rgb_topic,
        grasp_overlay_topic=grasp_overlay_topic,
        seg_overlay_topic=seg_overlay_topic,
    )

    root = tk.Tk()
    root.title("cobot2 운영 · 디버그 HMI (GT-Free 파지 · 실시간 외력 · 수동 조그 · 런타임 설정)")
    root.geometry("1380x930")

    # 최상단 통합 상태 바 + 항상 노출되는 비상 정지(STOP)
    topbar = ttk.Frame(root, padding=(8, 6))
    topbar.pack(fill="x")
    lbl_status = ttk.Label(
        topbar,
        text="상태: 연결 대기 중... (grasp_estimator_node & task_executor_node 기동 확인)",
        font=("Sans", 10, "bold"),
        foreground="#1c7ed6",
    )
    lbl_status.pack(side="left", fill="x", expand=True)

    btn_stop = tk.Button(
        topbar,
        text="■ 비상 정지 (STOP / Fail-Hold)",
        bg="#c92a2a",
        fg="white",
        activebackground="#a61e4d",
        activeforeground="white",
        font=("Sans", 10, "bold"),
        padx=14,
        pady=4,
        command=bridge.send_stop,
    )
    btn_stop.pack(side="right", padx=4)

    # 메인 2컬럼 레이아웃
    body = ttk.Frame(root, padding=6)
    body.pack(fill="both", expand=True)
    body.columnconfigure(0, weight=1)
    body.columnconfigure(1, weight=1)
    body.rowconfigure(0, weight=1)

    left_col = ttk.Frame(body)
    left_col.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

    cam_panel = CameraGraspPanel(left_col, bridge)
    cam_panel.pack(fill="x", pady=(0, 6))

    force_panel = ForceMonitorPanel(left_col, bridge)
    force_panel.pack(fill="x")

    right_col = ttk.Frame(body)
    right_col.grid(row=0, column=1, sticky="nsew")
    right_col.rowconfigure(0, weight=0)
    right_col.rowconfigure(1, weight=1)
    right_col.columnconfigure(0, weight=1)

    nb = ttk.Notebook(right_col)
    nb.grid(row=0, column=0, sticky="nsew", pady=(0, 6))

    task_panel = TaskAndConfigPanel(nb, bridge)
    manual_panel = ManualControlPanel(nb, bridge)
    nb.add(task_panel, text=" 태스크 실행 · 런타임 설정 ")
    nb.add(manual_panel, text=" 수동 조그 · 임의 좌표 · RG2 ")

    log_panel = StructuredLogPanel(right_col, bridge)
    log_panel.grid(row=1, column=0, sticky="nsew")

    def _poll() -> None:
        cam_panel.refresh()
        force_panel.refresh()
        manual_panel.refresh()
        log_panel.refresh()

        with bridge.lock:
            tel = dict(bridge.latest_telemetry)
        if tel:
            busy_txt = f"실행 중 ({tel.get('active_task_id')})" if tel.get("busy") else "대기 (IDLE)"
            lbl_status.configure(
                text=f"환경={tel.get('environment')} | {busy_txt} | phase={tel.get('active_phase')} | "
                f"파지={tel.get('holding_object')} | 외력상한={tel.get('safety_max_force_n', 20.0):.1f}N",
                foreground="#d9480f" if tel.get("busy") else "#2b8a3e",
            )
        root.after(70, _poll)

    def _on_close() -> None:
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_close)
    bridge.log(
        "INFO",
        "준비 완료. [관찰자세 (LOOKOUT)] 후 영상에서 클릭(PCA) 또는 드래그(축 직접 지정)하고 태스크를 실행하세요.",
    )
    root.after(70, _poll)
    try:
        root.mainloop()
    finally:
        bridge.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description="cobot2 모듈형 운영·디버그 HMI 콘솔")
    parser.add_argument("--rgb-topic", default="/camera/color/image_raw")
    parser.add_argument("--grasp-overlay-topic", default="/cobot2/grasp_overlay")
    parser.add_argument("--seg-overlay-topic", default="/seg/overlay")
    args = parser.parse_args()
    run_hmi(
        rgb_topic=args.rgb_topic,
        grasp_overlay_topic=args.grasp_overlay_topic,
        seg_overlay_topic=args.seg_overlay_topic,
    )


if __name__ == "__main__":
    main()
