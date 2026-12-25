#!/usr/bin/env bash
# Portable launcher for Isaac Sim 5.1.0 Python scripts with ROS 2 Jazzy bridge libraries.
# Usage: ./scripts/run_sim.sh sim/<script>.py [args...]
set -euo pipefail

if [ $# -lt 1 ]; then
  echo "Usage: $0 <python_script> [args...]" >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAACSIM_ROOT="${ISAACSIM_ROOT:-$HOME/isaacsim}"
export ROS_DISTRO="${ROS_DISTRO:-jazzy}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-122}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"

BRIDGE_LIB="${ISAACSIM_ROOT}/exts/isaacsim.ros2.bridge/${ROS_DISTRO}/lib"
if [ ! -d "${BRIDGE_LIB}" ]; then
  echo "[ERROR] Isaac Sim ROS 2 bridge lib dir not found: ${BRIDGE_LIB}" >&2
  exit 1
fi

export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+${LD_LIBRARY_PATH}:}${BRIDGE_LIB}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

exec "${ISAACSIM_ROOT}/python.sh" "$@"
