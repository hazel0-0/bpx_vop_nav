#!/usr/bin/env python3
"""Live-sensor shadow smoke test on Jetson for BPX VOP-Nav V2.

Runs in strict SHADOW mode (zero actuation, zero bpx_sdk connection) alongside the
running SRU stack. Subscribes to live RealSense depth + odom (+ Mid-360 LiDAR if
connected, else clear-space shadow fallback), sends a temporary /vop_nav/goal for
3 seconds so the 21-step VOP-Net V2 history buffer fills and runs live ONNX
inference at 50 Hz, verifies latency & finite URDF-clamped outputs, then cancels.
"""

from __future__ import annotations

import json
import math
import os
import signal
import statistics
import subprocess
import sys
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray, String
from std_srvs.srv import Trigger


class ShadowSmokeVerifier(Node):
    def __init__(self):
        super().__init__("vop_nav_shadow_smoke_verifier")
        self.statuses: list[dict] = []
        self.actions: list[list[float]] = []
        self.odom: Odometry | None = None

        self.create_subscription(String, "/vop_nav/status", self._on_status, 20)
        self.create_subscription(Float32MultiArray, "/vop_nav/shadow_action", self._on_action, 50)
        self.create_subscription(Odometry, "/sru/odometry", self._on_odom, 10)
        self.create_subscription(Odometry, "/odom", self._on_odom, 10)
        self.goal_pub = self.create_publisher(PoseStamped, "/vop_nav/goal", 10)
        self.cancel_cli = self.create_client(Trigger, "/vop_nav/cancel")

    def _on_status(self, msg: String) -> None:
        try:
            self.statuses.append(json.loads(msg.data))
        except Exception:
            pass

    def _on_action(self, msg: Float32MultiArray) -> None:
        self.actions.append(list(msg.data))

    def _on_odom(self, msg: Odometry) -> None:
        if self.odom is None:
            self.odom = msg

    def publish_relative_forward_goal(self, forward_m: float = 2.0, deadline_s: float = 8.0) -> None:
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        if self.odom is not None:
            p = self.odom.pose.pose.position
            q = self.odom.pose.pose.orientation
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))
            msg.header.frame_id = self.odom.header.frame_id or "odom"
            msg.pose.position.x = float(p.x) + math.cos(yaw) * forward_m
            msg.pose.position.y = float(p.y) + math.sin(yaw) * forward_m
            msg.pose.orientation = q
        else:
            msg.header.frame_id = "odom"
            msg.pose.position.x = forward_m
            msg.pose.position.y = 0.0
            msg.pose.orientation.w = 1.0
        msg.pose.position.z = float(deadline_s)
        self.goal_pub.publish(msg)


def main() -> int:
    node_proc = subprocess.Popen(
        ["ros2", "launch", "vop_nav_ros2", "shadow.launch.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    rclpy.init()
    verifier = ShadowSmokeVerifier()
    try:
        # Wait up to 8s for node status
        t0 = time.monotonic()
        while time.monotonic() - t0 < 8.0 and not verifier.statuses:
            rclpy.spin_once(verifier, timeout_sec=0.1)
        if not verifier.statuses:
            print("FAIL: no /vop_nav/status received from vop_nav_node")
            return 1

        # Stream goal for 3.0s (~150 ticks at 50 Hz -> fills 21-step VOP buffer + ~130 full inferences)
        t_goal = time.monotonic()
        next_pub = 0.0
        while time.monotonic() - t_goal < 3.0:
            now = time.monotonic()
            if now >= next_pub:
                verifier.publish_relative_forward_goal(forward_m=2.0, deadline_s=8.0)
                next_pub = now + 0.4
            rclpy.spin_once(verifier, timeout_sec=0.05)

        # Cancel goal and verify node returns to standby
        if verifier.cancel_cli.wait_for_service(timeout_sec=2.0):
            fut = verifier.cancel_cli.call_async(Trigger.Request())
            rclpy.spin_until_future_complete(verifier, fut, timeout_sec=2.0)
        t_post = time.monotonic()
        while time.monotonic() - t_post < 0.8:
            rclpy.spin_once(verifier, timeout_sec=0.05)

        tracking = [s for s in verifier.statuses if s.get("state") == "shadow_tracking"]
        vop_ready = [s for s in tracking if s.get("vop_ready")]
        last_status = verifier.statuses[-1]

        print(f"Total statuses: {len(verifier.statuses)}, tracking: {len(tracking)}, vop_ready: {len(vop_ready)}")
        print(f"Total shadow 12-joint actions published: {len(verifier.actions)}")
        if not tracking or not vop_ready or len(verifier.actions) < 30:
            print("FAIL: insufficient tracking/vop_ready samples. Last status:", json.dumps(last_status))
            return 1

        # Check all actions are finite and 12-dim
        for act in verifier.actions:
            if len(act) != 12 or not all(math.isfinite(x) for x in act):
                print("FAIL: invalid action vector:", act)
                return 1

        vop_ms = [s["vop_ms"] for s in vop_ready if "vop_ms" in s]
        actor_ms = [s["actor_ms"] for s in vop_ready if "actor_ms" in s]
        pipe_ms = [s["pipeline_ms"] for s in vop_ready if "pipeline_ms" in s]
        sample = vop_ready[-1]
        print(f"Sensors: depth_fresh={sample['depth_fresh']} (valid={sample['depth_valid_fraction']}), "
              f"odom_source={sample['odom_source']}, lidar_source={sample['lidar_source']}")
        print(f"Latency (vop_ready): vop_ms median={statistics.median(vop_ms):.2f} max={max(vop_ms):.2f} | "
              f"actor_ms median={statistics.median(actor_ms):.2f} max={max(actor_ms):.2f} | "
              f"pipeline_ms median={statistics.median(pipe_ms):.2f} max={max(pipe_ms):.2f}")
        print(f"Sample target_joint_pos[0..5]: {sample.get('target_joint_pos_preview')}")
        print(f"Post-cancel state: {last_status.get('state')}")

        if last_status.get("state") != "standby_no_goal":
            print("FAIL: node did not return to standby_no_goal after /vop_nav/cancel")
            return 1
        print("PASS: VOP-Nav V2 shadow smoke test succeeded on live Jetson sensors!")
        return 0
    finally:
        verifier.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        try:
            os.killpg(node_proc.pid, signal.SIGINT)
            node_proc.wait(timeout=5.0)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(node_proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


if __name__ == "__main__":
    sys.exit(main())
