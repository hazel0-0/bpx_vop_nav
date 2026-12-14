"""Pose-aware conversion of 40 physical LiDAR rays to heading-frame ranges."""

import math

import torch


RAY_COUNT = 40
RANGE_MIN_M = 0.12
RANGE_MAX_M = 6.0


def heading_scan(ranges, directions_w, quaternion_wxyz):
    """Resample a scan by horizontal bearing and project endpoints onto XY."""
    if ranges.ndim != 2 or tuple(ranges.shape[1:]) != (RAY_COUNT,):
        raise ValueError(f'ranges must have shape (batch, {RAY_COUNT})')
    if tuple(directions_w.shape) != (*ranges.shape, 3):
        raise ValueError('directions must have shape (batch, 40, 3)')
    if tuple(quaternion_wxyz.shape) != (ranges.shape[0], 4):
        raise ValueError('quaternion must have shape (batch, 4) in wxyz order')

    w, x, y, z = quaternion_wxyz.unbind(-1)
    heading = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    cosine, sine = heading.cos()[:, None], heading.sin()[:, None]
    dx, dy = directions_w[..., 0], directions_w[..., 1]
    heading_x = cosine * dx + sine * dy
    heading_y = -sine * dx + cosine * dy
    bearing = torch.atan2(heading_y, heading_x)

    delta = bearing[:, 1:] - bearing[:, :-1]
    delta = torch.atan2(delta.sin(), delta.cos())
    unwrapped = torch.cat((bearing[:, :1], bearing[:, :1] + delta.cumsum(-1)), -1)
    extended_bearing = torch.cat((unwrapped, unwrapped[:, :1] + 2 * math.pi), -1)
    extended_distance = torch.cat((ranges * torch.sqrt(heading_x.square() + heading_y.square()),
                                   (ranges[:, :1] * torch.sqrt(heading_x[:, :1].square()
                                                               + heading_y[:, :1].square()))), -1)

    target = -math.pi + torch.arange(RAY_COUNT, device=ranges.device, dtype=ranges.dtype) * (2 * math.pi / RAY_COUNT)
    target = unwrapped[:, :1] + torch.remainder(target[None, :] - unwrapped[:, :1], 2 * math.pi)
    upper = (extended_bearing[..., None] <= target[:, None, :]).sum(1).clamp(1, RAY_COUNT)
    lower = upper - 1
    low_angle = extended_bearing.gather(1, lower)
    high_angle = extended_bearing.gather(1, upper)
    fraction = (target - low_angle) / (high_angle - low_angle).clamp_min(1e-12)
    low_range = extended_distance.gather(1, lower)
    high_range = extended_distance.gather(1, upper)
    return ((1 - fraction) * low_range + fraction * high_range).clamp(RANGE_MIN_M, RANGE_MAX_M)


def torso_reproject_scan(
    ranges,
    hit_valid,
    ray_starts_xy_w,
    directions_xy_w,
    target_origin_xy_w,
    target_quat_wxyz,
    max_segment_gap: float = 0.5,
):
    """Reproject LiDAR ray hits from sensor origin to target torso heading frame.

    Preserves the physical sensor near-field blind zone (ranges already clamped
    at the sensor origin), uses only valid hit points (never interpolates miss
    rays), and intersects continuous obstacle segments (adjacent valid hits
    within ``max_segment_gap``) with the 40 uniform torso-centered rays so close
    rear surfaces have no angular holes.

    Passing frame-t ``target_origin_xy_w`` and ``target_quat_wxyz`` with earlier
    frames' ``ray_starts_xy_w``/``directions_xy_w`` performs both torso centering
    and ego-motion compensation in one step.
    """
    if ranges.ndim != 2 or tuple(ranges.shape[1:]) != (RAY_COUNT,):
        raise ValueError(f'ranges must have shape (batch, {RAY_COUNT})')
    if hit_valid.shape != ranges.shape:
        raise ValueError('hit_valid must have shape (batch, 40)')
    if directions_xy_w.shape != (*ranges.shape, 2):
        raise ValueError('directions_xy_w must have shape (batch, 40, 2)')
    if ray_starts_xy_w.ndim == 2:
        if ray_starts_xy_w.shape != (ranges.shape[0], 2):
            raise ValueError('ray_starts_xy_w must have shape (batch, 2) or (batch, 40, 2)')
        ray_starts_xy_w = ray_starts_xy_w[:, None, :]
    elif ray_starts_xy_w.shape != (*ranges.shape, 2):
        raise ValueError('ray_starts_xy_w must have shape (batch, 2) or (batch, 40, 2)')
    if target_origin_xy_w.shape != (ranges.shape[0], 2):
        raise ValueError('target_origin_xy_w must have shape (batch, 2)')
    if target_quat_wxyz.shape != (ranges.shape[0], 4):
        raise ValueError('target_quat_wxyz must have shape (batch, 4)')

    device, dtype = ranges.device, ranges.dtype
    hit_valid = hit_valid.bool()
    hit_xy_w = ray_starts_xy_w + ranges[..., None] * directions_xy_w
    rel_w = hit_xy_w - target_origin_xy_w[:, None, :]

    w, x, y, z = target_quat_wxyz.unbind(-1)
    heading = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y.square() + z.square()))
    cosine, sine = heading.cos()[:, None], heading.sin()[:, None]
    hx = cosine * rel_w[..., 0] + sine * rel_w[..., 1]
    hy = -sine * rel_w[..., 0] + cosine * rel_w[..., 1]
    pts = torch.stack((hx, hy), dim=-1)

    r_pt = pts.norm(dim=-1)
    theta_pt = torch.atan2(hy, hx)
    step = 2.0 * math.pi / RAY_COUNT
    bin_idx = torch.floor((theta_pt + math.pi + 0.5 * step) / step).long() % RAY_COUNT

    out = torch.full((ranges.shape[0], RAY_COUNT), RANGE_MAX_M, device=device, dtype=dtype)
    r_valid = torch.where(hit_valid, r_pt, torch.full_like(r_pt, RANGE_MAX_M))
    out.scatter_reduce_(1, bin_idx, r_valid, reduce='amin', include_self=True)

    # Intersect continuous obstacle segments with the 40 target torso rays.
    p0 = pts
    p1 = torch.roll(pts, -1, dims=1)
    d_seg = p1 - p0
    seg_valid = hit_valid & torch.roll(hit_valid, -1, dims=1) & (d_seg.norm(dim=-1) < max_segment_gap)

    target_angles = -math.pi + torch.arange(RAY_COUNT, device=device, dtype=dtype) * step
    ux = target_angles.cos()[None, None, :]  # [1, 1, 40_ray]
    uy = target_angles.sin()[None, None, :]  # [1, 1, 40_ray]

    p0x, p0y = p0[..., 0:1], p0[..., 1:2]      # [B, 40_seg, 1]
    dx, dy = d_seg[..., 0:1], d_seg[..., 1:2]  # [B, 40_seg, 1]

    # Solve t * u - s * d_seg = p0 using 2D cross products.
    denom = ux * dy - uy * dx
    safe_denom = torch.where(denom.abs() > 1e-7, denom, torch.ones_like(denom))
    t = (p0x * dy - p0y * dx) / safe_denom
    s = (p0x * uy - p0y * ux) / safe_denom

    inter_valid = seg_valid[..., None] & (denom.abs() > 1e-7) & (t > 0.0) & (s >= 0.0) & (s <= 1.0)
    t_valid = torch.where(inter_valid, t, torch.full_like(t, RANGE_MAX_M))
    out = torch.minimum(out, t_valid.amin(dim=1))

    return out.clamp(RANGE_MIN_M, RANGE_MAX_M)
