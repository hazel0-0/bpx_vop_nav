"""Unit tests for torso-centered LiDAR reprojection, ego-motion compensation, and V2 Stage 2/3 upgrades."""
import math
from pathlib import Path
import tempfile

import torch

from assets.mdp.reward_math import goal_projected_agility_reward
from loco_rl.modules import BasicNavActorCritic, VOPNavActorCritic
from stage2.config import ModelConfig, input_config, label_config, validate_contract
from stage2.inference import OnlineVOP
from stage2.metrics import batch_metrics, vop_loss
from stage2.model import VOPNet
from stage2.scan import RAY_COUNT, torso_reproject_scan


def _make_rays(yaw=0.0):
    angles = -math.pi + torch.arange(RAY_COUNT, dtype=torch.float32) * (2.0 * math.pi / RAY_COUNT) + yaw
    return torch.stack((angles.cos(), angles.sin()), dim=-1)[None]


def _quat_yaw(yaw):
    return torch.tensor([[math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]], dtype=torch.float32)


def test_torso_reproject_eliminates_parallax_and_keeps_miss_rays():
    # Robot torso at (0, 0), yaw = 0; LiDAR mounted at (+0.255, 0).
    # Single hit point directly left of torso at (0.0, 0.35), all other rays miss.
    lidar_origin = torch.tensor([[0.255, 0.0]], dtype=torch.float32)
    target_pt = torch.tensor([0.0, 0.35], dtype=torch.float32)
    rel_from_sensor = target_pt - lidar_origin[0]
    sensor_dist = float(rel_from_sensor.norm())
    sensor_angle = math.atan2(float(rel_from_sensor[1]), float(rel_from_sensor[0]))

    dirs = _make_rays(0.0)
    # Put one ray directly toward target_pt
    ray_angles = torch.atan2(dirs[0, :, 1], dirs[0, :, 0])
    idx = int(torch.argmin(torch.atan2((ray_angles - sensor_angle).sin(), (ray_angles - sensor_angle).cos()).abs()))
    dirs[0, idx] = rel_from_sensor / sensor_dist

    ranges = torch.full((1, RAY_COUNT), 6.0)
    valid = torch.zeros((1, RAY_COUNT), dtype=torch.bool)
    ranges[0, idx] = sensor_dist
    valid[0, idx] = True

    out = torso_reproject_scan(
        ranges, valid, lidar_origin, dirs,
        torch.tensor([[0.0, 0.0]], dtype=torch.float32), _quat_yaw(0.0),
    )
    # Bin for +pi/2 is index 30 (-pi + 30 * 2pi/40 = +pi/2).
    assert abs(float(out[0, 30]) - 0.35) < 1e-4, f'expected 0.35 at +90 deg bin, got {out[0, 30]}'
    # Miss rays must stay 6.0 (never interpolated).
    other = torch.cat((out[0, :30], out[0, 31:]))
    assert torch.allclose(other, torch.full_like(other, 6.0)), 'miss rays were altered'


def test_torso_reproject_rear_wall_no_holes():
    # Continuous rear wall at x = -0.55; sensor at (+0.255, 0) sees it at dx = -0.805.
    lidar_origin = torch.tensor([[0.255, 0.0]], dtype=torch.float32)
    dirs = _make_rays(0.0)
    # Intersect each ray with x = -0.55 (only rays with dx < -0.1)
    dx = dirs[0, :, 0]
    t = (-0.55 - 0.255) / torch.where(dx < -0.1, dx, torch.ones_like(dx))
    valid = (dx < -0.1) & (t > 0.12) & (t <= 6.0)
    ranges = torch.where(valid, t, torch.full_like(t, 6.0))[None]
    out = torso_reproject_scan(
        ranges, valid[None], lidar_origin, dirs,
        torch.tensor([[0.0, 0.0]], dtype=torch.float32), _quat_yaw(0.0),
    )
    # Rear bins around -pi (index 0, 1, 2, 38, 39) must all see the wall cleanly (<= 0.65 m).
    for b in (38, 39, 0, 1, 2):
        assert float(out[0, b]) < 0.65, f'hole in rear bin {b}: {out[0, b]}'


def test_ego_motion_compensation_static_wall():
    # Stationary wall at x = 2.0. Frame 0: robot at (0,0), yaw=0. Frame 1: robot at (0.5, 0.2), yaw=0.4.
    def cast_wall_x2(robot_xy, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        lidar_xy = robot_xy + torch.tensor([0.255 * c, 0.255 * s])
        dirs = _make_rays(yaw)
        dx = dirs[0, :, 0]
        t = (2.0 - lidar_xy[0]) / torch.where(dx > 0.15, dx, torch.ones_like(dx))
        valid = (dx > 0.15) & (t > 0.12) & (t <= 6.0)
        ranges = torch.where(valid, t, torch.full_like(t, 6.0))[None]
        return ranges, valid[None], lidar_xy[None], dirs

    p0, y0 = torch.tensor([0.0, 0.0]), 0.0
    p1, y1 = torch.tensor([0.5, 0.2]), 0.4
    r0, v0, s0, d0 = cast_wall_x2(p0, y0)
    r1, v1, s1, d1 = cast_wall_x2(p1, y1)
    # Reproject BOTH frame 0 and frame 1 into frame 1's torso heading frame.
    scan0_in_1 = torso_reproject_scan(r0, v0, s0, d0, p1[None], _quat_yaw(y1))
    scan1_in_1 = torso_reproject_scan(r1, v1, s1, d1, p1[None], _quat_yaw(y1))
    # Directly toward wall in frame 1 (angle = -y1 = -0.4 rad -> around bin 17..19): should agree closely!
    for b in (17, 18, 19):
        assert abs(float(scan0_in_1[0, b] - scan1_in_1[0, b])) < 0.05, (b, scan0_in_1[0, b], scan1_in_1[0, b])


def test_vopnet_allow_empty_and_asymmetric_loss():
    cfg = ModelConfig(channels=(8, 12, 16), hidden=32, maximum=4.5, allow_empty=True)
    model = VOPNet(cfg)
    hist = torch.full((4, 5, 40), 2.0)
    pred, logit = model.forward_with_logits(hist)
    assert pred.shape == (4, 360, 2) and logit.shape == (4, 360)
    target = torch.zeros(4, 360, 2)
    target[:, :300, 0] = 0.5
    target[:, :300, 1] = 2.0
    loss, _ = vop_loss(pred, target, alpha=0.2, unsafe_weight=4.0, nonempty_logit=logit, empty_weight=0.5)
    assert torch.isfinite(loss) and loss.item() > 0
    m = batch_metrics(pred.detach(), target, alpha=0.2, unsafe_weight=4.0, nonempty_logit=logit.detach(), empty_weight=0.5)
    assert 'empty_recall' in m

    # Asymmetric check: overestimating upper bound by +0.5 hurts more than underestimating by -0.5.
    t_box = torch.tensor([[[0.5, 2.0]]])
    p_unsafe = torch.tensor([[[0.5, 2.5]]])
    p_safe = torch.tensor([[[0.5, 1.5]]])
    l_unsafe, _ = vop_loss(p_unsafe, t_box, alpha=0.0, unsafe_weight=4.0)
    l_safe, _ = vop_loss(p_safe, t_box, alpha=0.0, unsafe_weight=4.0)
    assert l_unsafe.item() > 2.0 * l_safe.item()


def test_online_vop_v2_strided_and_contract():
    cfg = ModelConfig(channels=(8, 12, 16), hidden=32, maximum=4.5, allow_empty=True)
    model = VOPNet(cfg)
    ic = input_config(0.02, [0.12, 6.0], history_stride=5, scan_mode='torso_ego_compensated')
    lc = label_config(1.0, 4.5, 0.35)
    saved = dict(schema_version=1, model=model.state_dict(), model_config=dict(
        channels=cfg.channels, hidden=cfg.hidden, maximum=cfg.maximum, allow_empty=True),
        input_config=ic, label_config=lc)
    assert validate_contract(saved, control_dt=0.02, ranges=[0.12, 6.0], radius=0.35, maximum=4.5) == (5, 'torso_ego_compensated')
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / 'best.pt'
        torch.save(saved, ckpt)
        online = OnlineVOP(ckpt, num_envs=2, device='cpu', control_dt=0.02)
        assert online.buf_len == 21
        ranges = torch.full((2, 40), 3.0)
        valid = torch.ones((2, 40), dtype=torch.bool)
        starts = torch.zeros((2, 40, 2))
        dirs = _make_rays(0.0).expand(2, 40, 2)
        dirs3 = torch.cat((dirs, torch.zeros((2, 40, 1))), dim=-1)
        pos = torch.zeros((2, 2))
        quat = _quat_yaw(0.0).expand(2, 4)
        for step in range(20):
            online.update_from_sensor(ranges, valid, starts, dirs3, pos, quat, stamp=step)
            assert not online.valid.any()
        out = online.update_from_sensor(ranges, valid, starts, dirs3, pos, quat, stamp=20)
        assert online.valid.all() and out.shape == (2, 360, 2) and torch.isfinite(out).all()


def test_goal_projected_agility_no_sideways_farming():
    goal = torch.tensor([[5.0, 0.0], [5.0, 0.0], [5.0, 0.0], [0.2, 0.0]])
    vel = torch.tensor([[0.0, 2.0], [-1.5, 0.0], [1.25, 0.0], [0.0, 0.0]])
    r = goal_projected_agility_reward(vel, goal, max_speed=2.5)
    assert float(r[0]) == 0.0, 'sideways motion must get 0 reward'
    assert float(r[1]) == 0.0, 'backward motion must get 0 reward'
    assert abs(float(r[2]) - 0.5) < 1e-6
    assert float(r[3]) == 1.0, 'inside goal radius must get 1.0'


def test_warm_start_basicnav_to_vopnav():
    basic = BasicNavActorCritic(254, 254, 12)
    vop = VOPNavActorCritic(977, 977, 12)
    src = basic.state_dict()
    dst = vop.state_dict()
    for key, val in dst.items():
        if key in src and src[key].shape == val.shape:
            dst[key].copy_(src[key])
        elif key.endswith('.fusion.0.weight'):
            dst[key].mul_(0.05)
            dst[key][:, :46].copy_(src[key][:, :46])
            dst[key][:, 49:49 + 128].copy_(src[key][:, 46:46 + 128])
    vop.load_state_dict(dst)
    obs = torch.randn(4, 977)
    out = vop.act_inference(obs)
    assert out.shape == (4, 12) and torch.isfinite(out).all()


def test_stage2_equivariant_80x_augmentation_matches_vo_physics():
    from stage2.geometry import safe_intervals
    from stage2.train.run import augment_equivariant_batch

    # Asymmetric moving cylinder: pos=(1.8, 0.7), vel=(-0.9, 0.4), radius=0.65
    p0 = torch.tensor([[[1.8, 0.7]]], dtype=torch.float64)
    v0 = torch.tensor([[[-0.9, 0.4]]], dtype=torch.float64)
    r0 = torch.tensor([[0.65]], dtype=torch.float64)
    en = torch.tensor([[True]])
    vo0 = safe_intervals(p0, v0, r0, en, horizon=1.0, maximum=4.5).float()  # [1, 360, 2]

    # Synthetic 5-frame LiDAR with a unique spike at angle bin i=23 (-180 + 23*9 = +27 deg)
    hist0 = torch.full((1, 5, 40), 6.0)
    hist0[0, :, 23] = 1.9

    for flip in (False, True):
        for k in (0, 1, 7, 10, 20, 39):
            h_aug, vo_aug = augment_equivariant_batch(hist0, vo0, shifts=[k], flips=[flip])
            # Transform physical scene by the exact same group element:
            # First mirror (y -> -y) if flip, then rotate CCW by +k * 9 deg.
            # Wait: check algebra: index mapping reads old[(-((i - k) % 40)) % 40] = old[(k - i) % 40]
            # which sends theta_old -> theta_new = k*9 - theta_old = (+k*9) o (mirror)(theta_old)!
            ang = math.radians(9.0 * k)
            c, s = math.cos(ang), math.sin(ang)
            def xform(xy):
                x = xy[..., 0]
                y = -xy[..., 1] if flip else xy[..., 1]
                return torch.stack((c * x - s * y, s * x + c * y), dim=-1)
            vo_phys = safe_intervals(xform(p0), xform(v0), r0, en, horizon=1.0, maximum=4.5).float()
            assert torch.allclose(vo_aug, vo_phys, atol=1e-4), f'VO mismatch for flip={flip}, k={k}'

            # Check LiDAR spike moved to the exact matching angle bin:
            old_i = 23
            expected_i = (k - old_i) % 40 if flip else (old_i + k) % 40
            assert abs(float(h_aug[0, 0, expected_i]) - 1.9) < 1e-6, f'LiDAR mismatch for flip={flip}, k={k}'
            # Verify LiDAR bin aligns with VO angle bin 9 * expected_i:
            vo_angle = -math.pi + (9 * expected_i) * (math.pi / 180.0)
            lid_angle = -math.pi + expected_i * (2.0 * math.pi / 40.0)
            assert abs(vo_angle - lid_angle) < 1e-6


if __name__ == '__main__':
    test_torso_reproject_eliminates_parallax_and_keeps_miss_rays()
    test_torso_reproject_rear_wall_no_holes()
    test_ego_motion_compensation_static_wall()
    test_vopnet_allow_empty_and_asymmetric_loss()
    test_online_vop_v2_strided_and_contract()
    test_goal_projected_agility_no_sideways_farming()
    test_warm_start_basicnav_to_vopnav()
    test_stage2_equivariant_80x_augmentation_matches_vo_physics()
    print('ALL UNIT TESTS PASSED!')
