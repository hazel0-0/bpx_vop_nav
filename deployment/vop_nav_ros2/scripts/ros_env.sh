#!/usr/bin/env bash
# Isolated ROS 2 environment for VOP-Nav V2 (does NOT alter SRU workspace or services).
_vop_had_u=0
case $- in *u*) _vop_had_u=1; set +u ;; esac
source /opt/ros/humble/setup.bash
if [ -f /home/wheeltec/vop_nav_ws/install/setup.bash ]; then
    source /home/wheeltec/vop_nav_ws/install/setup.bash
fi
if [ "$_vop_had_u" -eq 1 ]; then set -u; fi
unset _vop_had_u
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file:///home/wheeltec/cyclonedds.xml
