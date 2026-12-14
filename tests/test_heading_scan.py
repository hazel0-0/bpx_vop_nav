import numpy as np
import pytest

torch = pytest.importorskip('torch')

from stage2.geometry import heading_lidar
from stage2.scan import heading_scan


def quaternion_from_rpy(roll, pitch, yaw):
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return torch.tensor([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ], dtype=torch.float32)


def rotate(quaternion, vector):
    qv = quaternion[1:].view(1, 1, 3).expand_as(vector)
    t = 2 * torch.linalg.cross(qv, vector, dim=-1)
    return vector + quaternion[0] * t + torch.linalg.cross(qv, t, dim=-1)


def test_scan_preserves_bin_order_and_reprojects_tilted_rays():
    angles = -np.pi + np.arange(40) * (2 * np.pi / 40)
    local = torch.tensor(np.stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)), -1),
                         dtype=torch.float32)[None]
    quaternion = quaternion_from_rpy(0.1, -0.15, np.pi / 2)
    directions = rotate(quaternion, local)
    ranges = torch.full((1, 40), 2.0)

    result = heading_scan(ranges, directions, quaternion[None])

    assert tuple(result.shape) == (1, 40)
    assert torch.isfinite(result).all()
    assert (result > 1.9).all()
    assert (result <= 2.0).all()


def test_offline_and_online_heading_scans_use_the_same_resampling():
    angles = -np.pi + np.arange(40) * (2 * np.pi / 40)
    direction = np.stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)), -1).astype(np.float32)
    ranges = np.broadcast_to((2.0 + 0.25 * np.cos(angles)).astype(np.float32), (1, 1, 40)).copy()
    root = np.zeros((1, 1, 13), dtype=np.float32)
    root[..., 3] = 1.0
    block = {
        'lidar_ranges': ranges,
        'lidar_directions_w': np.broadcast_to(direction, (1, 1, 40, 3)).copy(),
        'robot_root_state_w': root,
    }

    offline = heading_lidar(block)
    online = heading_scan(torch.from_numpy(ranges.reshape(1, 40)),
                          torch.from_numpy(block['lidar_directions_w'].reshape(1, 40, 3)),
                          torch.from_numpy(root[..., 3:7].reshape(1, 4)))

    np.testing.assert_allclose(offline.reshape(1, 40), online.numpy(), atol=0, rtol=0)
    np.testing.assert_allclose(offline.reshape(1, 40), ranges.reshape(1, 40), atol=1e-6, rtol=0)
