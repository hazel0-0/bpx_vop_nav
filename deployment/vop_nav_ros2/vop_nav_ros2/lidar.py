"""Mid-360 3D PointCloud2 -> 40-ray horizontal scan & exact torso-ego-compensated history.

Matches:
  - source/envs/bpx/nav_env_cfg.py (UP_LIDAR = x=0.255, y=0.0, z=0.075, pitch=+23.0 deg)
  - source/stage2/scan.py (RAY_COUNT=40, RANGE_MIN_M=0.12, RANGE_MAX_M=6.0, torso_reproject_scan)
  - source/stage2/inference.py (OnlineVOP ring buffer with history_stride=5, buf_len=21)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .math_utils import heading_from_base_rotmat, quat_wxyz_to_rotmat, quat_wxyz_to_yaw


RAY_COUNT = 40
RANGE_MIN_M = 0.12
RANGE_MAX_M = 6.0
RAY_STEP = 2.0 * math.pi / RAY_COUNT
TARGET_ANGLES = -math.pi + np.arange(RAY_COUNT, dtype=np.float64) * RAY_STEP
TARGET_DIRS_H = np.stack((np.cos(TARGET_ANGLES), np.sin(TARGET_ANGLES)), axis=-1)  # [40, 2]

# Exact BPX calibrated Mid-360 mount in base_link (matches mid360.yaml & nav_env_cfg.py).
DEFAULT_LIDAR_POS_IN_BASE = np.array([0.255, 0.0, 0.075], dtype=np.float64)
DEFAULT_LIDAR_PITCH_DEG = 23.0


def rotation_y(pitch_deg: float) -> np.ndarray:
    rad = math.radians(pitch_deg)
    c = math.cos(rad)
    s = math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def torso_reproject_scan_np(
    ranges: np.ndarray,
    hit_valid: np.ndarray,
    ray_starts_xy_w: np.ndarray,
    directions_xy_w: np.ndarray,
    target_origin_xy_w: np.ndarray,
    target_quat_wxyz: np.ndarray,
    max_segment_gap: float = 0.5,
) -> np.ndarray:
    """Exact NumPy port of source/stage2/scan.py::torso_reproject_scan.

    Args:
        ranges: [B, 40] float
        hit_valid: [B, 40] bool
        ray_starts_xy_w: [B, 2] or [B, 40, 2] float
        directions_xy_w: [B, 40, 2] float
        target_origin_xy_w: [B, 2] float
        target_quat_wxyz: [B, 4] float
    Returns:
        [B, 40] float32 ranges in [0.12, 6.0].
    """
    ranges = np.asarray(ranges, dtype=np.float64)
    hit_valid = np.asarray(hit_valid, dtype=bool)
    directions_xy_w = np.asarray(directions_xy_w, dtype=np.float64)
    ray_starts_xy_w = np.asarray(ray_starts_xy_w, dtype=np.float64)
    target_origin_xy_w = np.asarray(target_origin_xy_w, dtype=np.float64)
    target_quat_wxyz = np.asarray(target_quat_wxyz, dtype=np.float64)

    batch = ranges.shape[0]
    if ranges.shape != (batch, RAY_COUNT):
        raise ValueError(f"ranges must have shape (B, {RAY_COUNT}), got {ranges.shape}")
    if ray_starts_xy_w.ndim == 2:
        ray_starts_xy_w = ray_starts_xy_w[:, None, :]

    hit_xy_w = ray_starts_xy_w + ranges[..., None] * directions_xy_w
    rel_w = hit_xy_w - target_origin_xy_w[:, None, :]

    w, x, y, z = target_quat_wxyz[:, 0], target_quat_wxyz[:, 1], target_quat_wxyz[:, 2], target_quat_wxyz[:, 3]
    heading = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cosine = np.cos(heading)[:, None]
    sine = np.sin(heading)[:, None]
    hx = cosine * rel_w[..., 0] + sine * rel_w[..., 1]
    hy = -sine * rel_w[..., 0] + cosine * rel_w[..., 1]
    pts = np.stack((hx, hy), axis=-1)  # [B, 40, 2]

    r_pt = np.linalg.norm(pts, axis=-1)
    theta_pt = np.arctan2(hy, hx)
    bin_idx = np.floor((theta_pt + math.pi + 0.5 * RAY_STEP) / RAY_STEP).astype(np.int64) % RAY_COUNT

    out = np.full((batch, RAY_COUNT), RANGE_MAX_M, dtype=np.float64)
    r_valid = np.where(hit_valid, r_pt, RANGE_MAX_M)
    for b in range(batch):
        np.minimum.at(out[b], bin_idx[b], r_valid[b])

    # Intersect continuous obstacle segments with the 40 target torso rays.
    p0 = pts
    p1 = np.roll(pts, -1, axis=1)
    d_seg = p1 - p0
    seg_valid = hit_valid & np.roll(hit_valid, -1, axis=1) & (np.linalg.norm(d_seg, axis=-1) < max_segment_gap)

    ux = np.cos(TARGET_ANGLES)[None, None, :]  # [1, 1, 40]
    uy = np.sin(TARGET_ANGLES)[None, None, :]  # [1, 1, 40]

    p0x = p0[..., 0:1]
    p0y = p0[..., 1:2]
    dx = d_seg[..., 0:1]
    dy = d_seg[..., 1:2]

    denom = ux * dy - uy * dx
    safe_denom = np.where(np.abs(denom) > 1e-7, denom, 1.0)
    t = (p0x * dy - p0y * dx) / safe_denom
    s = (p0x * uy - p0y * ux) / safe_denom

    inter_valid = seg_valid[..., None] & (np.abs(denom) > 1e-7) & (t > 0.0) & (s >= 0.0) & (s <= 1.0)
    t_valid = np.where(inter_valid, t, RANGE_MAX_M)
    out = np.minimum(out, np.min(t_valid, axis=1))
    return np.clip(out, RANGE_MIN_M, RANGE_MAX_M).astype(np.float32)


@dataclass
class ScanFrame:
    sensor_ranges: np.ndarray      # [40] float32 in [0.12, 6.0], sensor-origin heading frame
    hit_valid: np.ndarray          # [40] bool
    ray_start_xy_w: np.ndarray     # [2] float64 world XY of LiDAR origin
    ray_dirs_xy_w: np.ndarray      # [40, 2] float64 unit horizontal ray directions in world XY


class Mid360ScanProjector:
    """Projects Mid-360 PointCloud2 points into the 40-ray horizontal scan contract."""

    def __init__(
        self,
        lidar_pos_in_base: tuple[float, float, float] = (0.255, 0.0, 0.075),
        lidar_pitch_deg: float = DEFAULT_LIDAR_PITCH_DEG,
        z_slice_min_m: float = -0.15,
        z_slice_max_m: float = 0.35,
        min_range_m: float = RANGE_MIN_M,
        max_range_m: float = RANGE_MAX_M,
        self_filter_radius_m: float = 0.25,
    ):
        self.t_base_lidar = np.asarray(lidar_pos_in_base, dtype=np.float64).reshape(3)
        self.r_base_lidar = rotation_y(lidar_pitch_deg)
        self.z_slice_min = float(z_slice_min_m)
        self.z_slice_max = float(z_slice_max_m)
        self.min_range = float(min_range_m)
        self.max_range = float(max_range_m)
        self.self_filter_radius = float(self_filter_radius_m)

    def project_points(
        self,
        points_xyz_lidar: np.ndarray,
        robot_pos_xy_w: np.ndarray,
        robot_quat_wxyz: np.ndarray,
    ) -> ScanFrame:
        """Convert N x 3 points in livox_frame to the 40-ray sensor-origin scan + world metadata."""
        rot_wb = quat_wxyz_to_rotmat(robot_quat_wxyz)
        rot_hb = heading_from_base_rotmat(robot_quat_wxyz)
        yaw = quat_wxyz_to_yaw(robot_quat_wxyz)

        # LiDAR origin in heading frame & world XY
        origin_h = rot_hb @ self.t_base_lidar
        origin_w_xy = np.asarray(robot_pos_xy_w, dtype=np.float64).reshape(2) + (rot_wb @ self.t_base_lidar)[:2]

        # 40 horizontal ray unit directions in world XY (yaw-aligned heading frame)
        c, s = math.cos(yaw), math.sin(yaw)
        rot_wh_2d = np.array([[c, -s], [s, c]], dtype=np.float64)
        ray_dirs_xy_w = (TARGET_DIRS_H @ rot_wh_2d.T)

        ranges = np.full((RAY_COUNT,), self.max_range, dtype=np.float64)
        hit_valid = np.zeros((RAY_COUNT,), dtype=bool)

        pts = np.asarray(points_xyz_lidar, dtype=np.float64)
        if pts.ndim == 2 and pts.shape[0] > 0 and pts.shape[1] >= 3:
            pts = pts[:, :3]
            finite = np.isfinite(pts).all(axis=1)
            pts = pts[finite]
            if pts.shape[0] > 0:
                pts_base = pts @ self.r_base_lidar.T + self.t_base_lidar[None, :]
                # Filter out self-body reflections close to torso center.
                body_xy_dist = np.hypot(pts_base[:, 0], pts_base[:, 1])
                pts_h = pts_base @ rot_hb.T

                z_mask = (pts_h[:, 2] >= self.z_slice_min) & (pts_h[:, 2] <= self.z_slice_max)
                self_mask = body_xy_dist >= self.self_filter_radius
                keep = z_mask & self_mask
                if np.any(keep):
                    rel_xy = pts_h[keep, :2] - origin_h[:2][None, :]
                    dist = np.hypot(rel_xy[:, 0], rel_xy[:, 1])
                    in_range = (dist >= self.min_range) & (dist <= self.max_range)
                    if np.any(in_range):
                        rel_xy = rel_xy[in_range]
                        dist = dist[in_range]
                        angles = np.arctan2(rel_xy[:, 1], rel_xy[:, 0])
                        bins = np.floor((angles + math.pi + 0.5 * RAY_STEP) / RAY_STEP).astype(np.int64) % RAY_COUNT
                        np.minimum.at(ranges, bins, dist)
                        hit_valid[bins] = True

        return ScanFrame(
            sensor_ranges=np.clip(ranges, self.min_range, self.max_range).astype(np.float32),
            hit_valid=hit_valid,
            ray_start_xy_w=origin_w_xy,
            ray_dirs_xy_w=ray_dirs_xy_w,
        )

    def make_clear_frame(self, robot_pos_xy_w: np.ndarray, robot_quat_wxyz: np.ndarray) -> ScanFrame:
        return self.project_points(np.empty((0, 3), dtype=np.float64), robot_pos_xy_w, robot_quat_wxyz)


class OnlineVopHistoryBuffer:
    """NumPy equivalent of source/stage2/inference.py::OnlineVOP's torso_ego_compensated buffer."""

    def __init__(self, history_stride: int = 5, history_frames: int = 5, maximum_speed: float = 4.5):
        self.history_stride = int(history_stride)
        self.history_frames = int(history_frames)
        self.buf_len = 1 + (self.history_frames - 1) * self.history_stride
        self.maximum = float(maximum_speed)
        self.reset()

    def reset(self) -> None:
        self.raw_ranges = np.zeros((self.buf_len, RAY_COUNT), dtype=np.float64)
        self.raw_valid = np.zeros((self.buf_len, RAY_COUNT), dtype=bool)
        self.raw_starts = np.zeros((self.buf_len, 2), dtype=np.float64)
        self.raw_dirs = np.zeros((self.buf_len, RAY_COUNT, 2), dtype=np.float64)
        self.count = 0
        self.default_intervals = np.zeros((360, 2), dtype=np.float32)
        self.default_intervals[:, 1] = self.maximum

    @property
    def ready(self) -> bool:
        return self.count >= self.buf_len

    def push_and_build_history(
        self,
        frame: ScanFrame,
        robot_pos_xy_w: np.ndarray,
        robot_quat_wxyz: np.ndarray,
    ) -> np.ndarray | None:
        """Push one 50 Hz tick and return [1, 5, 40] float32 reprojected history if ready, else None."""
        self.raw_ranges[:-1] = self.raw_ranges[1:]
        self.raw_ranges[-1] = frame.sensor_ranges
        self.raw_valid[:-1] = self.raw_valid[1:]
        self.raw_valid[-1] = frame.hit_valid
        self.raw_starts[:-1] = self.raw_starts[1:]
        self.raw_starts[-1] = frame.ray_start_xy_w
        self.raw_dirs[:-1] = self.raw_dirs[1:]
        self.raw_dirs[-1] = frame.ray_dirs_xy_w
        self.count += 1

        if not self.ready:
            return None

        r_win = self.raw_ranges[:: self.history_stride]  # [5, 40]
        v_win = self.raw_valid[:: self.history_stride]   # [5, 40]
        s_win = self.raw_starts[:: self.history_stride]  # [5, 2]
        d_win = self.raw_dirs[:: self.history_stride]    # [5, 40, 2]
        t_xy = np.broadcast_to(np.asarray(robot_pos_xy_w, dtype=np.float64).reshape(1, 2), (self.history_frames, 2))
        t_q = np.broadcast_to(np.asarray(robot_quat_wxyz, dtype=np.float64).reshape(1, 4), (self.history_frames, 4))
        reproj = torso_reproject_scan_np(r_win, v_win, s_win, d_win, t_xy, t_q)  # [5, 40]
        return np.ascontiguousarray(reproj[None, :, :], dtype=np.float32)


def extract_xyz_from_pointcloud2(msg) -> np.ndarray:
    """Fast NumPy extractor for sensor_msgs/PointCloud2 x, y, z float32 fields."""
    n_points = int(msg.width) * int(msg.height)
    if n_points <= 0 or not msg.data:
        return np.empty((0, 3), dtype=np.float32)
    offsets = {}
    for f in msg.fields:
        if f.name in ("x", "y", "z"):
            offsets[f.name] = (int(f.offset), int(f.datatype))
    if len(offsets) < 3:
        return np.empty((0, 3), dtype=np.float32)

    endian = ">" if msg.is_bigendian else "<"
    # sensor_msgs/PointField FLOAT32 == 7, FLOAT64 == 8
    fmt_map = {7: endian + "f4", 8: endian + "f8"}
    try:
        dt = np.dtype(
            {
                "names": ["x", "y", "z"],
                "formats": [fmt_map[offsets["x"][1]], fmt_map[offsets["y"][1]], fmt_map[offsets["z"][1]]],
                "offsets": [offsets["x"][0], offsets["y"][0], offsets["z"][0]],
                "itemsize": int(msg.point_step),
            }
        )
    except KeyError as exc:
        raise ValueError(f"unsupported PointCloud2 xyz field datatype: {exc}") from exc

    buf = memoryview(msg.data)
    expected_bytes = n_points * int(msg.point_step)
    if len(buf) < expected_bytes:
        n_points = len(buf) // int(msg.point_step)
    arr = np.frombuffer(buf[: n_points * int(msg.point_step)], dtype=dt, count=n_points)
    xyz = np.column_stack((arr["x"], arr["y"], arr["z"])).astype(np.float32, copy=False)
    return xyz
