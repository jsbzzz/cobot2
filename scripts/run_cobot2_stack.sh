#!/usr/bin/env bash
# Launch full cobot2 ROS 2 stack (dsr bridge + RG2 + F/T + perception + task_executor) for Isaac Sim.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROS_DISTRO="${ROS_DISTRO:-jazzy}"
DOOSAN_WS="${DOOSAN_WS:-$HOME/workspace/doosan_ws}"
COMMON_ROS_WS="${COMMON_ROS_WS:-$HOME/workspace/common_ros_ws}"

export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-122}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"

set +u
source "/opt/ros/${ROS_DISTRO}/setup.bash"
[ -f "${DOOSAN_WS}/install/setup.bash" ] && source "${DOOSAN_WS}/install/setup.bash"
[ -f "${COMMON_ROS_WS}/install/setup.bash" ] && source "${COMMON_ROS_WS}/install/setup.bash"
[ -f "${REPO_ROOT}/install/setup.bash" ] && source "${REPO_ROOT}/install/setup.bash"
set -u

exec ros2 launch "${REPO_ROOT}/launch/cobot2_isaac.launch.py" "$@"
