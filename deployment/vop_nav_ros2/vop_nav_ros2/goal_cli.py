"""CLI goal publisher for BPX VOP-Nav V2 (/vop_nav/goal) with lease heartbeat and Ctrl+C cancel."""

from __future__ import annotations

import argparse
import math
import time

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_srvs.srv import Trigger

from .math_utils import quat_wxyz_to_yaw, xyzw_to_wxyz


class GoalSender(Node):
    def __init__(self, odom_topic: str, goal_topic: str, cancel_service: str):
        super().__init__("vop_nav_goal_cli")
        self.odom: Odometry | None = None
        self.create_subscription(Odometry, odom_topic, self._on_odom, 10)
        self.goal_pub = self.create_publisher(PoseStamped, goal_topic, 10)
        self.cancel_cli = self.create_client(Trigger, cancel_service)

    def _on_odom(self, msg: Odometry) -> None:
        self.odom = msg

    def wait_for_odom(self, timeout_s: float = 5.0) -> Odometry:
        deadline = time.monotonic() + timeout_s
        while rclpy.ok() and self.odom is None:
            rclpy.spin_once(self, timeout_sec=0.05)
            if time.monotonic() >= deadline:
                raise TimeoutError("Timed out waiting for odometry message")
        assert self.odom is not None
        return self.odom

    def publish_goal(self, x: float, y: float, yaw: float, deadline_s: float, frame_id: str) -> None:
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = frame_id
        msg.pose.position.x = float(x)
        msg.pose.position.y = float(y)
        msg.pose.position.z = float(deadline_s)
        msg.pose.orientation.z = math.sin(yaw * 0.5)
        msg.pose.orientation.w = math.cos(yaw * 0.5)
        self.goal_pub.publish(msg)

    def send_cancel(self) -> None:
        if self.cancel_cli.wait_for_service(timeout_sec=1.0):
            fut = self.cancel_cli.call_async(Trigger.Request())
            rclpy.spin_until_future_complete(self, fut, timeout_sec=1.5)


def main(args=None) -> None:
    parser = argparse.ArgumentParser(description="Send a goal with lease heartbeat to VOP-Nav V2.")
    parser.add_argument("--forward", type=float, default=None, help="Forward offset (m) relative to current pose")
    parser.add_argument("--left", type=float, default=0.0, help="Left offset (m) relative to current pose")
    parser.add_argument("--x", type=float, default=None, help="Absolute target X in odom frame")
    parser.add_argument("--y", type=float, default=None, help="Absolute target Y in odom frame")
    parser.add_argument("--yaw", type=float, default=None, help="Target yaw (rad), defaults to current yaw")
    parser.add_argument("--deadline", type=float, default=8.0, help="Task deadline in seconds (1..9)")
    parser.add_argument("--duration", type=float, default=0.0, help="Optional auto-stop duration in seconds (0 = until Ctrl+C)")
    parser.add_argument("--odom-topic", default="/sru/odometry", help="Odometry topic for relative goals")
    parser.add_argument("--fallback-odom-topic", default="/odom", help="Fallback odom topic if primary times out")
    parser.add_argument("--goal-topic", default="/vop_nav/goal")
    parser.add_argument("--cancel-service", default="/vop_nav/cancel")
    parsed = parser.parse_args()

    if parsed.forward is None and (parsed.x is None or parsed.y is None):
        parser.error("Specify either --forward (relative) or --x and --y (absolute).")

    rclpy.init(args=args)
    node = GoalSender(parsed.odom_topic, parsed.goal_topic, parsed.cancel_service)
    try:
        frame_id = "camera_init"
        if parsed.forward is not None:
            try:
                odom = node.wait_for_odom(timeout_s=2.0)
            except TimeoutError:
                node.get_logger().warn(f"Primary odom {parsed.odom_topic} silent, falling back to {parsed.fallback_odom_topic}")
                node.create_subscription(Odometry, parsed.fallback_odom_topic, node._on_odom, 10)
                odom = node.wait_for_odom(timeout_s=3.0)
            frame_id = odom.header.frame_id or frame_id
            p = odom.pose.pose.position
            q = odom.pose.pose.orientation
            cur_yaw = quat_wxyz_to_yaw(xyzw_to_wxyz([q.x, q.y, q.z, q.w]))
            tx = float(p.x) + math.cos(cur_yaw) * parsed.forward - math.sin(cur_yaw) * parsed.left
            ty = float(p.y) + math.sin(cur_yaw) * parsed.forward + math.cos(cur_yaw) * parsed.left
            tyaw = cur_yaw if parsed.yaw is None else parsed.yaw
        else:
            tx = float(parsed.x)
            ty = float(parsed.y)
            tyaw = 0.0 if parsed.yaw is None else parsed.yaw

        node.get_logger().info(
            f"Streaming /vop_nav/goal xy=({tx:.2f}, {ty:.2f}) yaw={tyaw:.2f} deadline={parsed.deadline:.1f}s frame={frame_id}"
        )
        start = time.monotonic()
        while rclpy.ok():
            node.publish_goal(tx, ty, tyaw, parsed.deadline, frame_id)
            rclpy.spin_once(node, timeout_sec=0.05)
            time.sleep(0.45)
            if parsed.duration > 0.0 and (time.monotonic() - start) >= parsed.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        node.send_cancel()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
