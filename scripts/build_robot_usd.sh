#!/usr/bin/env bash
# Expand M0609+RG2+D435i xacro -> URDF (ROS 2 Py 3.12) and build Isaac Sim USD (Py 3.11).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROS_DISTRO="${ROS_DISTRO:-jazzy}"
DOOSAN_WS="${DOOSAN_WS:-$HOME/workspace/doosan_ws}"
ISAACSIM_ROOT="${ISAACSIM_ROOT:-$HOME/isaacsim}"

if [ ! -f "/opt/ros/${ROS_DISTRO}/setup.bash" ]; then
  echo "[ERROR] /opt/ros/${ROS_DISTRO}/setup.bash not found." >&2
  exit 1
fi
if [ ! -f "${DOOSAN_WS}/install/setup.bash" ]; then
  echo "[ERROR] ${DOOSAN_WS}/install/setup.bash not found (set DOOSAN_WS if located elsewhere)." >&2
  exit 1
fi
if [ ! -x "${ISAACSIM_ROOT}/python.sh" ]; then
  echo "[ERROR] ${ISAACSIM_ROOT}/python.sh not found (set ISAACSIM_ROOT if located elsewhere)." >&2
  exit 1
fi

echo "[1/2] Expanding xacro -> assets/m0609_rg2_d435i.urdf (ROS 2 ${ROS_DISTRO})"
(
  # ROS setup scripts may read unset variables under set -u.
  set +u
  source "/opt/ros/${ROS_DISTRO}/setup.bash"
  source "${DOOSAN_WS}/install/setup.bash"
  set -u
  export DOOSAN_WS
  python3 "${REPO_ROOT}/sim/expand_urdf.py" "$@"
)

echo "[2/2] Importing URDF -> assets/m0609_rg2_d435i.usd (Isaac Sim Python 3.11)"
"${ISAACSIM_ROOT}/python.sh" "${REPO_ROOT}/sim/build_robot_usd.py"
