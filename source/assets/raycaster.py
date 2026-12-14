"""BPX horizontal LiDAR rays with the calibrated sensor origin."""

import torch

from isaaclab.sensors.ray_caster import MultiMeshRayCaster
from isaaclab.sensors.ray_caster.ray_cast_utils import obtain_world_pose_from_view
from isaaclab.utils.math import combine_frame_transforms, quat_apply, quat_apply_inverse, quat_mul, yaw_quat


class BpxHorizontalMultiMeshRayCaster(MultiMeshRayCaster):
    """Cast a yaw-aligned horizontal scan from the fully transformed LiDAR origin."""

    def _initialize_rays_impl(self):
        super()._initialize_rays_impl()
        mount_quat = torch.tensor(self.cfg.offset.rot, device=self.device).expand(self.num_rays, 4)
        self._bpx_pattern_directions = quat_apply_inverse(mount_quat, self.ray_directions[0])

    def _update_ray_infos(self, env_ids):
        pos_w, quat_w = obtain_world_pose_from_view(self._view, env_ids)
        pos_w, quat_w = combine_frame_transforms(
            pos_w, quat_w, self._offset[0][env_ids], self._offset[1][env_ids]
        )

        count = len(env_ids)
        yaw = yaw_quat(quat_w)
        full_rotation = quat_w[:, None, :].expand(-1, self.num_rays, -1).reshape(-1, 4)
        yaw_rotation = yaw[:, None, :].expand(-1, self.num_rays, -1).reshape(-1, 4)
        local_starts = self.ray_starts[env_ids].reshape(-1, 3)
        local_directions = self._bpx_pattern_directions[None].expand(count, -1, -1).reshape(-1, 3)

        starts_w = quat_apply(full_rotation, local_starts).reshape(count, self.num_rays, 3)
        starts_w += pos_w[:, None] + self.drift[env_ids, None]
        cast_drift = quat_apply(yaw, self.ray_cast_drift[env_ids])
        starts_w[..., :2] += cast_drift[:, None, :2]
        directions_w = quat_apply(yaw_rotation, local_directions).reshape(count, self.num_rays, 3)

        self._data.pos_w[env_ids] = starts_w[:, 0]
        mount_quat = torch.tensor(self.cfg.offset.rot, device=self.device).expand(count, 4)
        self._data.quat_w[env_ids] = quat_mul(quat_w, mount_quat)
        self._ray_starts_w[env_ids] = starts_w
        self._ray_directions_w[env_ids] = directions_w


def bpx_lidar_ranges(env, sensor_cfg):
    """Read BPX horizontal ranges from calibrated origins in the heading frame."""
    from stage2.scan import heading_scan

    sensor = env.scene[sensor_cfg.name]
    distance = (sensor.data.ray_hits_w - sensor._ray_starts_w).norm(dim=-1)
    distance = torch.nan_to_num(distance, nan=6.0, posinf=6.0).clamp(0.12, 6.0)
    return heading_scan(distance, sensor._ray_directions_w, env.scene["robot"].data.root_quat_w)


def bpx_lidar_ranges_torso(env, sensor_cfg):
    """Read BPX horizontal ranges reprojected from calibrated LiDAR origin to torso center."""
    from stage2.scan import RANGE_MAX_M, RANGE_MIN_M, torso_reproject_scan

    sensor = env.scene[sensor_cfg.name]
    hit = sensor.data.ray_hits_w
    raw_distance = (hit - sensor._ray_starts_w).norm(dim=-1)
    hit_valid = torch.isfinite(hit).all(dim=-1) & (raw_distance <= RANGE_MAX_M)
    ranges = torch.nan_to_num(raw_distance, nan=RANGE_MAX_M, posinf=RANGE_MAX_M).clamp(RANGE_MIN_M, RANGE_MAX_M)
    robot = env.scene["robot"].data
    return torso_reproject_scan(
        ranges,
        hit_valid,
        sensor._ray_starts_w[..., :2],
        sensor._ray_directions_w[..., :2],
        robot.root_pos_w[:, :2],
        robot.root_quat_w,
    )
