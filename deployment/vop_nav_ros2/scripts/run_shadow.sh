#!/usr/bin/env bash
set -euo pipefail
source /home/wheeltec/vop_nav_ws/src/vop_nav_ros2/scripts/ros_env.sh
echo "[VOP-Nav V2] Starting SHADOW mode (zero actuation, safe alongside SRU services)..."
exec ros2 launch vop_nav_ros2 shadow.launch.py "$@"
