#!/usr/bin/env bash
# Launch common_ros_ws universal_seg_tools (Stage 1 + Stage 2) pre-mapped for Isaac Sim D435i.
# Extra ros2 launch arguments override defaults, e.g.:
#   ./scripts/run_perception.sh backend:=fastsam conf:=0.3
set -euo pipefail

ROS_DISTRO="${ROS_DISTRO:-jazzy}"
COMMON_ROS_WS="${COMMON_ROS_WS:-$HOME/workspace/common_ros_ws}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-122}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"

if [ ! -f "${COMMON_ROS_WS}/install/setup.bash" ]; then
  echo "[ERROR] ${COMMON_ROS_WS}/install/setup.bash not found (set COMMON_ROS_WS if located elsewhere)." >&2
  exit 1
fi

set +u
source "/opt/ros/${ROS_DISTRO}/setup.bash"
source "${COMMON_ROS_WS}/install/setup.bash"
set -u

exec ros2 launch universal_seg_tools seg_rgbd.launch.py \
  backend:=yoloe \
  device:=cuda:0 \
  rgb_topic:=/camera/color/image_raw \
  depth_topic:=/camera/aligned_depth_to_color/image_raw \
  camera_info_topic:=/camera/color/camera_info \
  image_transport:=raw \
  "$@"
