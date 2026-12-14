"""Unit tests for Mid-360 40-ray projection and exact NumPy/PyTorch torso_reproject_scan parity."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

from vop_nav_ros2.lidar import (
    Mid360ScanProjector,
    OnlineVopHistoryBuffer,
    RAY_COUNT,
    RANGE_MAX_M,
    rotation_y,
    torso_reproject_scan_np,
)


def test_mid360_forward_wall_projection():
    proj = Mid360ScanProjector()
    # Place a point directly in front of the robot in base_link at (x=2.255, y=0.0, z=0.075),
    # which is 2.0 m ahead of the LiDAR origin (0.255, 0.0, 0.075).
    p_base = np.array([[2.255, 0.0, 0.075]], dtype=np.float64)
    p_lidar = (p_base - proj.t_base_lidar[None, :]) @ rotation_y(23.0)  # R_base_lidar^T

    frame = proj.project_points(
        p_lidar,
        robot_pos_xy_w=np.array([0.0, 0.0]),
        robot_quat_wxyz=np.array([1.0, 0.0, 0.0, 0.0]),
    )
    # Ray 20 corresponds to angle 0 rad (-pi + 20 * 2*pi/40 = 0).
    assert frame.hit_valid[20]
    assert frame.sensor_ranges[20] == pytest.approx(2.0, abs=1e-3)
    assert frame.sensor_ranges[0] == pytest.approx(RANGE_MAX_M)


def test_online_vop_buffer_stride_and_ready():
    proj = Mid360ScanProjector()
    buf = OnlineVopHistoryBuffer(history_stride=5, history_frames=5, maximum_speed=4.5)
    assert buf.buf_len == 21
    pos = np.array([0.0, 0.0])
    quat = np.array([1.0, 0.0, 0.0, 0.0])
    frame = proj.make_clear_frame(pos, quat)
    for i in range(20):
        assert buf.push_and_build_history(frame, pos, quat) is None
    hist = buf.push_and_build_history(frame, pos, quat)
    assert hist is not None
    assert hist.shape == (1, 5, RAY_COUNT)
    assert np.allclose(hist, RANGE_MAX_M)


def test_torso_reproject_parity_with_pytorch_source():
    torch = pytest.importorskip("torch")
    repo_source = Path(__file__).resolve().parents[3] / "source"
    if not (repo_source / "stage2" / "scan.py").is_file():
        pytest.skip("bpx_vop_nav source/stage2/scan.py not available in this checkout")
    sys.path.insert(0, str(repo_source))
    from stage2.scan import torso_reproject_scan as pt_reproject

    rng = np.random.default_rng(1234)
    B = 5
    ranges = rng.uniform(0.3, 5.5, size=(B, RAY_COUNT)).astype(np.float32)
    hit_valid = rng.random(size=(B, RAY_COUNT)) > 0.15
    starts = rng.uniform(-1.0, 1.0, size=(B, 2)).astype(np.float32)
    angles = -math.pi + np.arange(RAY_COUNT) * (2.0 * math.pi / RAY_COUNT)
    yaws = rng.uniform(-math.pi, math.pi, size=(B,))
    dirs = np.zeros((B, RAY_COUNT, 2), dtype=np.float32)
    for b in range(B):
        dirs[b, :, 0] = np.cos(angles + yaws[b])
        dirs[b, :, 1] = np.sin(angles + yaws[b])
    t_xy = rng.uniform(-0.5, 0.5, size=(B, 2)).astype(np.float32)
    t_yaw = rng.uniform(-math.pi, math.pi, size=(B,))
    t_q = np.stack([np.cos(t_yaw / 2), np.zeros(B), np.zeros(B), np.sin(t_yaw / 2)], axis=-1).astype(np.float32)

    np_out = torso_reproject_scan_np(ranges, hit_valid, starts, dirs, t_xy, t_q)
    pt_out = pt_reproject(
        torch.from_numpy(ranges),
        torch.from_numpy(hit_valid),
        torch.from_numpy(starts),
        torch.from_numpy(dirs),
        torch.from_numpy(t_xy),
        torch.from_numpy(t_q),
    ).numpy()
    assert np.allclose(np_out, pt_out, atol=1e-4), f"max diff: {np.max(np.abs(np_out - pt_out))}"
