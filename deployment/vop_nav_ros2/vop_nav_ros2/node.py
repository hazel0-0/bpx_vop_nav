"""Standalone 50 Hz ROS 2 node for BPX VOP-Nav V2 (Shadow & Live JointLevelControl).

Isolation guarantees with respect to SRU (~/sru_policy_ws & ~/robot_deploy):
  - Subscribes read-only to existing sensor topics (/camera/camera/depth/*, /livox/lidar, /sru/odometry or /odom).
  - Publishes ONLY under /vop_nav/* topics and /vop_nav/* services.
  - Defaults to mode='shadow' (zero hardware actuation, never touches bpx_sdk).
  - Live mode requires BOTH mode='live' AND confirm_live=True, refuses missing LiDAR/depth/odom/joint state.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CameraInfo, Image, PointCloud2
from std_msgs.msg import Float32MultiArray, String
from std_srvs.srv import Trigger

from .depth import VopDepthPreprocessor
from .joint_backend import BpxLiveJointBackend, ShadowJointBackend
from .lidar import Mid360ScanProjector, extract_xyz_from_pointcloud2
from .math_utils import body_vel_to_heading_vel, quat_wxyz_to_yaw, xyzw_to_wxyz
from .policy import ACTION_DIM, VopNavV2Policy
from .safety import JointSafetyGate, SafetyConfig


def _image_msg_to_numpy(msg: Image) -> np.ndarray:
    enc = str(msg.encoding).strip().upper()
    if enc in ("16UC1", "MONO16", "TYPE_16UC1"):
        dtype = np.uint16
    elif enc in ("32FC1", "TYPE_32FC1"):
        dtype = np.float32
    else:
        raise ValueError(f"unsupported image encoding: {msg.encoding}")
    arr = np.frombuffer(msg.data, dtype=dtype)
    expected = int(msg.height) * int(msg.width)
    if arr.size < expected:
        raise ValueError(f"image buffer too small: {arr.size} < {expected}")
    return arr[:expected].reshape((int(msg.height), int(msg.width)))


class VopNavNode(Node):
    def __init__(self):
        super().__init__("vop_nav_v2")

        # Parameters
        self.declare_parameter("mode", "shadow")
        self.declare_parameter("confirm_live", False)
        self.declare_parameter("control_rate_hz", 50.0)
        self.declare_parameter("vop_onnx_path", "/home/wheeltec/vop_nav_ws/models/vop_net_v2.onnx")
        self.declare_parameter("actor_onnx_path", "/home/wheeltec/vop_nav_ws/models/vop_nav_v2_actor.onnx")
        self.declare_parameter("manifest_path", "/home/wheeltec/vop_nav_ws/models/model_manifest.json")
        self.declare_parameter("onnx_threads", 2)

        self.declare_parameter("depth_topic", "/camera/camera/depth/image_rect_raw")
        self.declare_parameter("camera_info_topic", "/camera/camera/depth/camera_info")
        self.declare_parameter("lidar_topic", "/livox/lidar")
        self.declare_parameter("odom_topic", "/sru/odometry")
        self.declare_parameter("fallback_odom_topic", "/odom")
        self.declare_parameter("allow_fallback_odom_in_shadow", True)
        self.declare_parameter("allow_missing_lidar_in_shadow", True)

        self.declare_parameter("goal_topic", "/vop_nav/goal")
        self.declare_parameter("status_topic", "/vop_nav/status")
        self.declare_parameter("shadow_action_topic", "/vop_nav/shadow_action")
        self.declare_parameter("vop_summary_topic", "/vop_nav/vop_summary")
        self.declare_parameter("cancel_service", "/vop_nav/cancel")
        self.declare_parameter("log_jsonl_path", "/home/wheeltec/vop_nav_ws/logs/vop_nav_v2.jsonl")

        self.declare_parameter("lidar_pos_in_base", [0.255, 0.0, 0.075])
        self.declare_parameter("lidar_pitch_deg", 23.0)
        self.declare_parameter("lidar_z_slice_min_m", -0.15)
        self.declare_parameter("lidar_z_slice_max_m", 0.35)
        self.declare_parameter("lidar_self_filter_radius_m", 0.25)

        self.declare_parameter("robot_ip", "10.21.20.1")
        self.declare_parameter("robot_state_port", 43897)
        self.declare_parameter("joint_state_port", 43899)
        self.declare_parameter("kp", 30.0)
        self.declare_parameter("kd", 1.0)
        self.declare_parameter("action_clip", 4.0)
        self.declare_parameter("max_joint_step_rad", 0.20)
        self.declare_parameter("soft_start_duration_s", 2.0)
        self.declare_parameter("max_tilt_deg", 45.0)
        self.declare_parameter("goal_tolerance_m", 0.50)
        self.declare_parameter("goal_lease_s", 2.0)
        self.declare_parameter("default_goal_deadline_s", 8.0)
        self.declare_parameter("sdk_to_policy_joint_order", list(range(ACTION_DIM)))

        self.mode = str(self.get_parameter("mode").value).strip().lower()
        self.confirm_live = bool(self.get_parameter("confirm_live").value)
        if self.mode not in ("shadow", "live"):
            raise ValueError(f"mode must be 'shadow' or 'live', got '{self.mode}'")
        if self.mode == "live" and not self.confirm_live:
            raise RuntimeError(
                "Refusing live JointLevelControl without explicit confirm_live:=true. "
                "Use scripts/switch_to_vop_nav_live.sh to safely stop SRU/bpx_adapter first."
            )

        self.control_rate_hz = float(self.get_parameter("control_rate_hz").value)
        self.allow_fallback_odom_in_shadow = bool(self.get_parameter("allow_fallback_odom_in_shadow").value)
        self.allow_missing_lidar_in_shadow = bool(self.get_parameter("allow_missing_lidar_in_shadow").value)
        self.default_goal_deadline_s = float(self.get_parameter("default_goal_deadline_s").value)

        # Policy & preprocessors
        self.policy = VopNavV2Policy(
            vop_onnx_path=str(self.get_parameter("vop_onnx_path").value),
            actor_onnx_path=str(self.get_parameter("actor_onnx_path").value),
            manifest_path=str(self.get_parameter("manifest_path").value),
            intra_op_threads=int(self.get_parameter("onnx_threads").value),
        )
        self.depth_proc = VopDepthPreprocessor()
        lidar_pos = tuple(float(v) for v in self.get_parameter("lidar_pos_in_base").value)
        self.lidar_proc = Mid360ScanProjector(
            lidar_pos_in_base=lidar_pos,
            lidar_pitch_deg=float(self.get_parameter("lidar_pitch_deg").value),
            z_slice_min_m=float(self.get_parameter("lidar_z_slice_min_m").value),
            z_slice_max_m=float(self.get_parameter("lidar_z_slice_max_m").value),
            self_filter_radius_m=float(self.get_parameter("lidar_self_filter_radius_m").value),
        )

        self.safety_cfg = SafetyConfig(
            kp=float(self.get_parameter("kp").value),
            kd=float(self.get_parameter("kd").value),
            action_clip=float(self.get_parameter("action_clip").value),
            max_joint_step_rad=float(self.get_parameter("max_joint_step_rad").value),
            soft_start_duration_s=float(self.get_parameter("soft_start_duration_s").value),
            max_tilt_deg=float(self.get_parameter("max_tilt_deg").value),
            goal_tolerance_m=float(self.get_parameter("goal_tolerance_m").value),
            goal_lease_s=float(self.get_parameter("goal_lease_s").value),
        )
        self.safety = JointSafetyGate(self.safety_cfg)

        # Hardware backend
        if self.mode == "shadow":
            self.backend = ShadowJointBackend(self.policy.default_joint_pos)
            self.backend.connect()
        else:
            self.backend = BpxLiveJointBackend(
                robot_ip=str(self.get_parameter("robot_ip").value),
                robot_state_port=int(self.get_parameter("robot_state_port").value),
                joint_state_port=int(self.get_parameter("joint_state_port").value),
                sdk_to_policy_order=list(self.get_parameter("sdk_to_policy_joint_order").value),
            )
            self.backend.connect()

        # Sensor state buffers
        self._depth_flat: np.ndarray | None = None
        self._depth_valid_frac: float = 0.0
        self._depth_rx_s: float = 0.0
        self._depth_err: str = "waiting for depth"

        self._lidar_points: np.ndarray | None = None
        self._lidar_rx_s: float = 0.0

        self._primary_odom = None
        self._primary_odom_rx_s: float = 0.0
        self._fallback_odom = None
        self._fallback_odom_rx_s: float = 0.0

        # Goal state
        self._goal_xy: np.ndarray | None = None
        self._goal_yaw: float = 0.0
        self._goal_key: tuple[float, float, float] | None = None
        self._goal_rx_s: float = 0.0
        self._goal_start_s: float = 0.0
        self._goal_deadline_s: float = self.default_goal_deadline_s
        self._goal_reached: bool = False
        self._goal_cancelled: bool = False
        self._live_soft_start_done: bool = False

        # Telemetry & logging
        log_path = str(self.get_parameter("log_jsonl_path").value).strip()
        self._log_file = None
        if log_path:
            p = Path(log_path).expanduser()
            p.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = p.open("a", encoding="utf-8")
        self._tick_count = 0
        self._last_status_pub_s = 0.0

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )
        reliable_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        # Read-only sensor subscriptions
        self.create_subscription(CameraInfo, str(self.get_parameter("camera_info_topic").value), self._on_camera_info, sensor_qos)
        self.create_subscription(Image, str(self.get_parameter("depth_topic").value), self._on_depth, sensor_qos)
        self.create_subscription(PointCloud2, str(self.get_parameter("lidar_topic").value), self._on_lidar, sensor_qos)
        self.create_subscription(Odometry, str(self.get_parameter("odom_topic").value), self._on_primary_odom, reliable_qos)
        fallback_odom = str(self.get_parameter("fallback_odom_topic").value).strip()
        if fallback_odom:
            self.create_subscription(Odometry, fallback_odom, self._on_fallback_odom, reliable_qos)

        # Isolated VOP-Nav command/status interfaces
        self.create_subscription(PoseStamped, str(self.get_parameter("goal_topic").value), self._on_goal, reliable_qos)
        self.status_pub = self.create_publisher(String, str(self.get_parameter("status_topic").value), 10)
        self.shadow_action_pub = self.create_publisher(Float32MultiArray, str(self.get_parameter("shadow_action_topic").value), 10)
        self.vop_summary_pub = self.create_publisher(String, str(self.get_parameter("vop_summary_topic").value), 10)
        self.create_service(Trigger, str(self.get_parameter("cancel_service").value), self._on_cancel)

        self.timer = self.create_timer(1.0 / self.control_rate_hz, self._on_tick)
        self.get_logger().info(
            f"VOP-Nav V2 node started: mode={self.mode}, rate={self.control_rate_hz:.1f}Hz, "
            f"vop_onnx={self.policy.vop_onnx_path.name}, actor_onnx={self.policy.actor_onnx_path.name}"
        )

    def _on_camera_info(self, msg: CameraInfo) -> None:
        try:
            self.depth_proc.update_camera_info(msg)
        except ValueError as exc:
            self._depth_err = str(exc)

    def _on_depth(self, msg: Image) -> None:
        try:
            img = _image_msg_to_numpy(msg)
            flat, valid_frac = self.depth_proc.prepare(img, msg.encoding, msg.header.frame_id)
            self._depth_flat = flat
            self._depth_valid_frac = valid_frac
            self._depth_rx_s = time.monotonic()
            self._depth_err = ""
        except ValueError as exc:
            self._depth_err = str(exc)

    def _on_lidar(self, msg: PointCloud2) -> None:
        try:
            self._lidar_points = extract_xyz_from_pointcloud2(msg)
            self._lidar_rx_s = time.monotonic()
        except ValueError as exc:
            self.get_logger().warn(f"LiDAR parse failed: {exc}")

    def _on_primary_odom(self, msg: Odometry) -> None:
        self._primary_odom = msg
        self._primary_odom_rx_s = time.monotonic()

    def _on_fallback_odom(self, msg: Odometry) -> None:
        self._fallback_odom = msg
        self._fallback_odom_rx_s = time.monotonic()

    def _on_goal(self, msg: PoseStamped) -> None:
        gx = float(msg.pose.position.x)
        gy = float(msg.pose.position.y)
        q = msg.pose.orientation
        gyaw = quat_wxyz_to_yaw(xyzw_to_wxyz([q.x, q.y, q.z, q.w]))
        # Optional deadline passed in pose.position.z if positive
        deadline = float(msg.pose.position.z) if msg.pose.position.z > 0.5 else self.default_goal_deadline_s
        if not (math.isfinite(gx) and math.isfinite(gy) and math.isfinite(gyaw)):
            return

        now_s = time.monotonic()
        key = (round(gx, 3), round(gy, 3), round(gyaw, 3))
        if key != self._goal_key:
            self._goal_xy = np.array([gx, gy], dtype=np.float64)
            self._goal_yaw = gyaw
            self._goal_key = key
            self._goal_start_s = now_s
            self._goal_deadline_s = min(9.0, max(1.0, deadline))
            self._goal_reached = False
            self._goal_cancelled = False
            self.policy.reset()
            self.get_logger().info(
                f"New VOP-Nav goal accepted: xy=({gx:.2f}, {gy:.2f}), yaw={gyaw:.2f}, deadline={self._goal_deadline_s:.1f}s"
            )
        if not self._goal_cancelled:
            self._goal_rx_s = now_s

    def _on_cancel(self, _req: Trigger.Request, resp: Trigger.Response) -> Trigger.Response:
        self._goal_cancelled = True
        self._goal_xy = None
        self._goal_key = None
        self._goal_reached = False
        self.policy.reset()
        self.backend.send_zero_command()
        resp.success = True
        resp.message = "VOP-Nav goal cancelled and command cleared"
        return resp

    def _select_odom(self, now_s: float) -> tuple[Odometry | None, str]:
        if self._primary_odom is not None and (now_s - self._primary_odom_rx_s) <= self.safety_cfg.odom_timeout_s:
            return self._primary_odom, "primary"
        if (
            self.mode == "shadow"
            and self.allow_fallback_odom_in_shadow
            and self._fallback_odom is not None
            and (now_s - self._fallback_odom_rx_s) <= self.safety_cfg.odom_timeout_s
        ):
            return self._fallback_odom, "fallback_leg_odom"
        return None, "none"

    def _publish_status(self, now_s: float, payload: dict) -> None:
        if (now_s - self._last_status_pub_s) >= 0.2 or payload.get("force_pub"):
            out = {k: v for k, v in payload.items() if k != "force_pub"}
            msg = String()
            msg.data = json.dumps(out, separators=(",", ":"))
            self.status_pub.publish(msg)
            self._last_status_pub_s = now_s

    def _on_tick(self) -> None:
        self._tick_count += 1
        now_s = time.monotonic()

        depth_fresh = (
            self._depth_flat is not None
            and (now_s - self._depth_rx_s) <= self.safety_cfg.depth_timeout_s
            and self._depth_valid_frac >= self.safety_cfg.min_depth_valid_fraction
        )
        lidar_fresh = (
            self._lidar_points is not None
            and (now_s - self._lidar_rx_s) <= self.safety_cfg.lidar_timeout_s
        )
        odom_msg, odom_source = self._select_odom(now_s)
        odom_fresh = odom_msg is not None

        if odom_fresh:
            p = odom_msg.pose.pose.position
            q = odom_msg.pose.pose.orientation
            tw = odom_msg.twist.twist
            robot_pos_xy = np.array([float(p.x), float(p.y)], dtype=np.float64)
            odom_quat_wxyz = xyzw_to_wxyz([q.x, q.y, q.z, q.w])
            odom_omega_body = np.array([float(tw.angular.x), float(tw.angular.y), float(tw.angular.z)], dtype=np.float32)
            lin_vel_body = np.array([float(tw.linear.x), float(tw.linear.y), float(tw.linear.z)], dtype=np.float64)
            lin_vel_heading = body_vel_to_heading_vel(lin_vel_body, odom_quat_wxyz)
        else:
            robot_pos_xy = np.zeros(2, dtype=np.float64)
            odom_quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            odom_omega_body = np.zeros(3, dtype=np.float32)
            lin_vel_heading = np.zeros(3, dtype=np.float32)

        proprio = self.backend.read_proprioception(now_s, odom_quat_wxyz, odom_omega_body)
        joint_fresh = proprio is not None and (now_s - proprio.timestamp_s) <= self.safety_cfg.joint_timeout_s

        # Build scan frame (real Mid-360 or shadow clear-space fallback if unplugged)
        robot_quat_for_scan = proprio.imu_quat_wxyz if proprio is not None else odom_quat_wxyz
        lidar_source = "livox"
        if lidar_fresh and self._lidar_points is not None:
            scan_frame = self.lidar_proc.project_points(self._lidar_points, robot_pos_xy, robot_quat_for_scan)
        elif self.mode == "shadow" and self.allow_missing_lidar_in_shadow:
            scan_frame = self.lidar_proc.make_clear_frame(robot_pos_xy, robot_quat_for_scan)
            lidar_source = "shadow_clear_fallback"
        else:
            scan_frame = None
            lidar_source = "missing"

        # Base status payload
        status = {
            "mode": self.mode,
            "state": "idle",
            "depth_fresh": depth_fresh,
            "depth_valid_fraction": round(self._depth_valid_frac, 4),
            "lidar_fresh": lidar_fresh,
            "lidar_source": lidar_source,
            "odom_fresh": odom_fresh,
            "odom_source": odom_source,
            "joint_fresh": joint_fresh,
            "vop_buffer_count": self.policy.vop_buffer.count,
            "vop_ready": self.policy.vop_buffer.ready,
            "goal_xy": [round(float(self._goal_xy[0]), 3), round(float(self._goal_xy[1]), 3)] if self._goal_xy is not None else None,
            "goal_reached": self._goal_reached,
        }

        # Attitude safety check
        if proprio is not None:
            att_ok, att_reason = self.safety.check_attitude_safe(proprio.projected_gravity)
            if not att_ok:
                status["state"] = f"safety_stop: {att_reason}"
                self.backend.send_zero_command()
                self._publish_status(now_s, status)
                return

        # Live mode requires soft-start ramp to nominal stand before tracking
        if self.mode == "live":
            if not joint_fresh:
                status["state"] = "waiting_joint_state"
                self.backend.send_zero_command()
                self._publish_status(now_s, status)
                return
            if not self._live_soft_start_done:
                cmd, done = self.safety.compute_soft_start(now_s, proprio.joint_pos, self.policy.default_joint_pos)
                self.backend.send_joint_target(cmd, self.safety_cfg.kp, self.safety_cfg.kd)
                self._live_soft_start_done = done
                status["state"] = "soft_start_ramp"
                self._publish_status(now_s, status)
                return

        # Check sensor readiness for inference
        missing = []
        if not depth_fresh:
            missing.append(f"depth({self._depth_err or 'stale'})")
        if not odom_fresh:
            missing.append("odom")
        if scan_frame is None:
            missing.append("lidar")
        if not joint_fresh:
            missing.append("joint_state")
        if missing:
            status["state"] = "waiting_" + "_".join(missing)
            if self.mode == "live" and proprio is not None:
                self.backend.send_joint_target(self.policy.default_joint_pos, self.safety_cfg.kp, self.safety_cfg.kd)
            self._publish_status(now_s, status)
            return

        # Check active goal lease
        goal_active = (
            self._goal_xy is not None
            and not self._goal_cancelled
            and (now_s - self._goal_rx_s) <= self.safety_cfg.goal_lease_s
        )
        if not goal_active:
            status["state"] = "standby_no_goal"
            if self.mode == "live":
                self.backend.send_joint_target(self.policy.default_joint_pos, self.safety_cfg.kp, self.safety_cfg.kd)
            self._publish_status(now_s, status)
            return

        goal_dist = float(np.linalg.norm(self._goal_xy - robot_pos_xy))
        if goal_dist <= self.safety_cfg.goal_tolerance_m:
            self._goal_reached = True

        if self._goal_reached:
            status["state"] = "goal_reached"
            status["goal_distance_m"] = round(goal_dist, 3)
            if self.mode == "live":
                self.backend.send_joint_target(self.policy.default_joint_pos, self.safety_cfg.kp, self.safety_cfg.kd)
            self._publish_status(now_s, status)
            return

        # Execute 50 Hz VOP-Net V2 + VOP-Nav V2 Actor inference
        robot_yaw = quat_wxyz_to_yaw(odom_quat_wxyz)
        remaining_time = max(0.0, self._goal_deadline_s - (now_s - self._goal_start_s))
        t_start = time.perf_counter()
        result = self.policy.step(
            ang_vel_body=proprio.imu_omega_body,
            projected_gravity=proprio.projected_gravity,
            robot_pos_xy_w=robot_pos_xy,
            robot_quat_wxyz=odom_quat_wxyz,
            robot_yaw=robot_yaw,
            lin_vel_heading=lin_vel_heading,
            goal_pos_xy_w=self._goal_xy,
            goal_yaw_w=self._goal_yaw,
            remaining_time_s=remaining_time,
            joint_pos=proprio.joint_pos,
            joint_vel=proprio.joint_vel,
            scan_frame=scan_frame,
            depth_flat_168=self._depth_flat,
        )
        safe_target = self.safety.filter_joint_target(
            result.raw_action,
            default_joint_pos=self.policy.default_joint_pos,
            action_scale=self.policy.action_scale,
            current_joint_pos=proprio.joint_pos,
        )
        total_ms = (time.perf_counter() - t_start) * 1000.0

        # Shadow mode records without actuating; Live mode sends JointLevelControl command
        self.backend.send_joint_target(safe_target, self.safety_cfg.kp, self.safety_cfg.kd)

        act_msg = Float32MultiArray()
        act_msg.data = [float(v) for v in safe_target]
        self.shadow_action_pub.publish(act_msg)

        status.update(
            {
                "state": "tracking" if self.mode == "live" else "shadow_tracking",
                "goal_distance_m": round(goal_dist, 3),
                "remaining_time_s": round(remaining_time, 2),
                "vop_ready": result.vop_ready,
                "vop_nonempty_ratio": round(result.vop_nonempty_ratio, 3),
                "vop_mean_max_speed_mps": round(result.vop_mean_max_speed, 3),
                "vop_ms": round(result.vop_ms, 2),
                "actor_ms": round(result.actor_ms, 2),
                "pipeline_ms": round(total_ms, 2),
                "target_joint_pos_preview": [round(float(v), 3) for v in safe_target[:6]],
            }
        )
        self._publish_status(now_s, status)

        if self._tick_count % 10 == 0:
            vop_msg = String()
            vop_msg.data = json.dumps(
                {
                    "ready": result.vop_ready,
                    "nonempty_ratio": round(result.vop_nonempty_ratio, 3),
                    "mean_max_speed_mps": round(result.vop_mean_max_speed, 3),
                    "min_lidar_m": round(float(np.min(scan_frame.sensor_ranges)), 3),
                }
            )
            self.vop_summary_pub.publish(vop_msg)

        if self._log_file is not None and self._tick_count % 5 == 0:
            rec = {
                "time_unix": time.time(),
                "mode": self.mode,
                "odom_source": odom_source,
                "lidar_source": lidar_source,
                "goal_distance_m": goal_dist,
                "vop_ready": result.vop_ready,
                "vop_ms": result.vop_ms,
                "actor_ms": result.actor_ms,
                "pipeline_ms": total_ms,
                "raw_action": [round(float(v), 4) for v in result.raw_action],
                "safe_target_joint_pos": [round(float(v), 4) for v in safe_target],
            }
            self._log_file.write(json.dumps(rec) + "\n")
            self._log_file.flush()

    def shutdown(self) -> None:
        self.backend.disconnect()
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass


def main(args=None) -> None:
    rclpy.init(args=args)
    node = VopNavNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
