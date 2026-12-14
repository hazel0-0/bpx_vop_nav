"""Quaternion and coordinate-frame utilities matching IsaacLab / bpx_vop_nav conventions."""

from __future__ import annotations

import math
import numpy as np


def wrap_to_pi(angle: float) -> float:
    return float(math.atan2(math.sin(angle), math.cos(angle)))


def xyzw_to_wxyz(quat_xyzw) -> np.ndarray:
    x, y, z, w = [float(v) for v in quat_xyzw]
    q = np.array([w, x, y, z], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / norm


def quat_wxyz_to_rotmat(quat_wxyz) -> np.ndarray:
    w, x, y, z = [float(v) for v in quat_wxyz]
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_wxyz_to_yaw(quat_wxyz) -> float:
    w, x, y, z = [float(v) for v in quat_wxyz]
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def quat_wxyz_to_rpy(quat_wxyz) -> tuple[float, float, float]:
    w, x, y, z = [float(v) for v in quat_wxyz]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.asin(max(-1.0, min(1.0, sinp)))

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def projected_gravity_body(quat_wxyz) -> np.ndarray:
    """Compute world gravity [0, 0, -1] expressed in body frame (matches IsaacLab)."""
    rot = quat_wxyz_to_rotmat(quat_wxyz)
    return (rot.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)).astype(np.float32)


def rot_world_to_heading_2d(vec_xy_w: np.ndarray, yaw: float) -> np.ndarray:
    """Rotate 2D world vector into yaw-only heading frame."""
    c = math.cos(yaw)
    s = math.sin(yaw)
    x = c * float(vec_xy_w[0]) + s * float(vec_xy_w[1])
    y = -s * float(vec_xy_w[0]) + c * float(vec_xy_w[1])
    return np.array([x, y], dtype=np.float64)


def body_vel_to_heading_vel(vel_body: np.ndarray, quat_wxyz) -> np.ndarray:
    """Convert body-frame linear velocity to yaw-only heading frame (matches mdp.heading_linear_velocity)."""
    rot_wb = quat_wxyz_to_rotmat(quat_wxyz)
    yaw = quat_wxyz_to_yaw(quat_wxyz)
    c = math.cos(yaw)
    s = math.sin(yaw)
    rot_hw = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    vel_w = rot_wb @ np.asarray(vel_body, dtype=np.float64)
    return (rot_hw @ vel_w).astype(np.float32)


def world_vel_to_heading_vel(vel_world: np.ndarray, yaw: float) -> np.ndarray:
    c = math.cos(yaw)
    s = math.sin(yaw)
    vx, vy, vz = [float(v) for v in vel_world]
    return np.array([c * vx + s * vy, -s * vx + c * vy, vz], dtype=np.float32)


def heading_from_base_rotmat(quat_wxyz) -> np.ndarray:
    """Return R_heading_from_base = R_z(-yaw) @ R_world_from_base (removes roll & pitch)."""
    rot_wb = quat_wxyz_to_rotmat(quat_wxyz)
    yaw = quat_wxyz_to_yaw(quat_wxyz)
    c = math.cos(yaw)
    s = math.sin(yaw)
    rot_hw = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rot_hw @ rot_wb
