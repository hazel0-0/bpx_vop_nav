import hashlib
from pathlib import Path

import torch

from .config import validate_contract
from .scan import heading_scan, torso_reproject_scan
from .model import load_model


class OnlineVOP:
    def __init__(self, checkpoint, num_envs, device, control_dt, radius=.35):
        checkpoint = Path(checkpoint).expanduser().resolve()
        self.model, saved = load_model(checkpoint, device)
        self.model.eval().requires_grad_(False)
        inputs, labels = saved['input_config'], saved['label_config']
        self.history_stride, self.scan_mode = validate_contract(
            saved, control_dt=control_dt, ranges=[.12, 6.],
            radius=radius, maximum=self.model.config.maximum)
        self.buf_len = 1 + 4 * self.history_stride
        self.maximum = self.model.config.maximum
        self.history = torch.zeros(num_envs, self.buf_len, 40, device=device)
        if self.scan_mode == 'torso_ego_compensated':
            self.raw_ranges = torch.zeros(num_envs, self.buf_len, 40, device=device)
            self.raw_valid = torch.zeros(num_envs, self.buf_len, 40, dtype=torch.bool, device=device)
            self.raw_starts = torch.zeros(num_envs, self.buf_len, 2, device=device)
            self.raw_dirs = torch.zeros(num_envs, self.buf_len, 40, 2, device=device)
        self.count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.stamp = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        self.intervals = torch.zeros(num_envs, 360, 2, device=device)
        self.intervals[..., 1] = self.maximum
        self.metadata = dict(sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                             input_config=inputs, label_config=labels)

    @property
    def valid(self):
        return self.count >= self.buf_len

    def reset(self, ids):
        self.history[ids] = 0
        if self.scan_mode == 'torso_ego_compensated':
            self.raw_ranges[ids] = 0
            self.raw_valid[ids] = False
            self.raw_starts[ids] = 0
            self.raw_dirs[ids] = 0
        self.count[ids] = 0
        self.stamp[ids] = -1
        self.intervals[ids] = 0
        self.intervals[ids, :, 1] = self.maximum

    @torch.no_grad()
    def update(self, scan, stamp):
        ids = (self.stamp != stamp).nonzero(as_tuple=True)[0]
        if not len(ids):
            return self.intervals
        self.history[ids, :-1] = self.history[ids, 1:].clone()
        self.history[ids, -1] = scan[ids]
        self.count[ids] += 1
        self.stamp[ids] = stamp
        ready = ids[self.valid[ids]]
        if len(ready):
            strided = self.history[ready, ::self.history_stride]
            prediction = self.model(strided)
            if not torch.isfinite(prediction).all():
                raise FloatingPointError('nonfinite online VOP prediction')
            self.intervals[ready] = prediction
        return self.intervals

    @torch.no_grad()
    def update_from_sensor(self, ranges, hit_valid, ray_starts_xy_w, directions_w,
                           robot_pos_xy_w, robot_quat_w, stamp):
        if self.scan_mode == 'sensor_heading':
            scan = heading_scan(ranges, directions_w, robot_quat_w)
            return self.update(scan, stamp)
        ids = (self.stamp != stamp).nonzero(as_tuple=True)[0]
        if not len(ids):
            return self.intervals
        self.raw_ranges[ids, :-1] = self.raw_ranges[ids, 1:].clone()
        self.raw_ranges[ids, -1] = ranges[ids]
        self.raw_valid[ids, :-1] = self.raw_valid[ids, 1:].clone()
        self.raw_valid[ids, -1] = hit_valid[ids]
        starts_xy = ray_starts_xy_w[:, 0] if ray_starts_xy_w.ndim == 3 else ray_starts_xy_w
        self.raw_starts[ids, :-1] = self.raw_starts[ids, 1:].clone()
        self.raw_starts[ids, -1] = starts_xy[ids]
        self.raw_dirs[ids, :-1] = self.raw_dirs[ids, 1:].clone()
        self.raw_dirs[ids, -1] = directions_w[ids, :, :2]
        self.count[ids] += 1
        self.stamp[ids] = stamp
        ready = ids[self.valid[ids]]
        if len(ready):
            n = len(ready)
            r_win = self.raw_ranges[ready, ::self.history_stride].reshape(n * 5, 40)
            v_win = self.raw_valid[ready, ::self.history_stride].reshape(n * 5, 40)
            s_win = self.raw_starts[ready, ::self.history_stride].reshape(n * 5, 2)
            d_win = self.raw_dirs[ready, ::self.history_stride].reshape(n * 5, 40, 2)
            t_xy = robot_pos_xy_w[ready, None, :].expand(n, 5, 2).reshape(n * 5, 2)
            t_q = robot_quat_w[ready, None, :].expand(n, 5, 4).reshape(n * 5, 4)
            reproj = torso_reproject_scan(r_win, v_win, s_win, d_win, t_xy, t_q).reshape(n, 5, 40)
            prediction = self.model(reproj)
            if not torch.isfinite(prediction).all():
                raise FloatingPointError('nonfinite online VOP prediction')
            self.intervals[ready] = prediction
        return self.intervals
