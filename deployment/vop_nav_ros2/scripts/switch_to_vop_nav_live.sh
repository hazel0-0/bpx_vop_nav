#!/usr/bin/env bash
# Safely switch from SRU (MotionLevelControl) to VOP-Nav V2 Live (JointLevelControl),
# and automatically restore SRU services when VOP-Nav exits.
set -euo pipefail

if [[ "${1:-}" != "--i-understand-joint-control" ]]; then
    echo "Refusing to enter LIVE 12-joint PD control without explicit confirmation."
    echo "Pre-flight checklist:"
    echo "  1. Mid-360 LiDAR (10.21.20.100) is connected and /sru/odometry + /livox/lidar are live."
    echo "  2. BPX robot (10.21.20.1) is on wired Ethernet and switched to DevelopingState."
    echo "  3. Clear space around the robot and keep emergency stop ready."
    echo ""
    echo "To proceed, run:"
    echo "  $0 --i-understand-joint-control"
    exit 1
fi
shift

restore_sru() {
    echo ""
    echo "[VOP-Nav V2] Restoring SRU stack (lightnav-bpx-stack & sru-control)..."
    systemctl --user start lightnav-bpx-stack.service sru-control.service || true
    systemctl --user is-active lightnav-bpx-stack.service sru-realsense.service sru-livox.service sru-fastlio.service sru-control.service || true
}
trap restore_sru EXIT INT TERM

echo "[VOP-Nav V2] Releasing MotionLevelControl: stopping sru-control and lightnav-bpx-stack..."
echo "[VOP-Nav V2] Keeping sensor services active: sru-realsense, sru-livox, sru-fastlio."
systemctl --user stop sru-control.service lightnav-bpx-stack.service
sleep 1.0

if pgrep -f "bpx_adapter" >/dev/null 2>&1; then
    echo "ERROR: bpx_adapter process is still running; aborting live launch to prevent SDK conflict."
    exit 1
fi

source /home/wheeltec/vop_nav_ws/src/vop_nav_ros2/scripts/ros_env.sh
echo "[VOP-Nav V2] Launching LIVE JointLevelControl node (Ctrl+C to stop and restore SRU)..."
ros2 launch vop_nav_ros2 live.launch.py confirm_live:=true "$@"
