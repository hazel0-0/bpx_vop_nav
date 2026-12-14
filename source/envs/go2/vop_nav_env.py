import torch
from stage2.inference import OnlineVOP, heading_scan
from .nav_env import Go2NavigationEnv


class VOPNavigationEnv(Go2NavigationEnv):
    def get_vop(self):
        # ObservationManager probes term dimensions during environment construction.
        if not hasattr(self, 'online_vop'):
            if not self.cfg.vop_checkpoint:
                raise ValueError('VOP-Nav requires --vop_checkpoint')
            self.online_vop = OnlineVOP(self.cfg.vop_checkpoint, self.num_envs,
                                        self.device, self.step_dt)
        sensor = self.scene['lidar']
        hit = sensor.data.ray_hits_w  # materialize the current lazy sensor buffers
        raw_dist = (hit - sensor._ray_starts_w).norm(dim=-1)
        hit_valid = torch.isfinite(hit).all(dim=-1) & (raw_dist <= 6.)
        ranges = torch.nan_to_num(raw_dist, nan=6., posinf=6.).clamp(.12, 6.)
        robot = self.scene['robot'].data
        self.online_vop.update_from_sensor(
            ranges,
            hit_valid,
            sensor._ray_starts_w[..., :2],
            sensor._ray_directions_w,
            robot.root_pos_w[:, :2],
            robot.root_quat_w,
            self._sim_step_counter,
        )
        return self.online_vop

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if hasattr(self, 'online_vop'):
            self.online_vop.reset(env_ids)
