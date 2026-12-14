"""Safety guards, physical URDF joint limits, soft-start ramp, and watchdogs for BPX VOP-Nav V2."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .policy import ACTION_DIM, DEFAULT_JOINT_POS


# 95% soft limits derived from BPX/bpx/urdf/bpx.urdf
URDF_SOFT95_LOWER = np.array([-0.829, -0.746, -2.615] * 4, dtype=np.float32)
URDF_SOFT95_UPPER = np.array([0.829, 2.476, -0.526] * 4, dtype=np.float32)


@dataclass
class SafetyConfig:
    kp: float = 30.0
    kd: float = 1.0
    action_clip: float = 4.0
    max_joint_step_rad: float = 0.20      # Max change per 20ms tick (~10 rad/s target slew)
    soft_start_duration_s: float = 2.0
    max_tilt_deg: float = 45.0
    goal_tolerance_m: float = 0.50
    goal_lease_s: float = 2.0
    depth_timeout_s: float = 0.5
    lidar_timeout_s: float = 0.5
    odom_timeout_s: float = 0.5
    joint_timeout_s: float = 0.1
    min_depth_valid_fraction: float = 0.20
    lower_limits: np.ndarray = None
    upper_limits: np.ndarray = None

    def __post_init__(self):
        if self.lower_limits is None:
            self.lower_limits = URDF_SOFT95_LOWER.copy()
        else:
            self.lower_limits = np.asarray(self.lower_limits, dtype=np.float32).reshape(ACTION_DIM)
        if self.upper_limits is None:
            self.upper_limits = URDF_SOFT95_UPPER.copy()
        else:
            self.upper_limits = np.asarray(self.upper_limits, dtype=np.float32).reshape(ACTION_DIM)


class JointSafetyGate:
    """Enforces physical joint clamps, rate limiting, tilt cutoff, and soft-start interpolation."""

    def __init__(self, cfg: SafetyConfig):
        self.cfg = cfg
        self._last_cmd: np.ndarray | None = None
        self._ramp_start_pos: np.ndarray | None = None
        self._ramp_start_time: float | None = None
        self._cos_max_tilt = math.cos(math.radians(cfg.max_tilt_deg))

    def reset(self, current_joint_pos: np.ndarray | None = None) -> None:
        self._last_cmd = (
            np.asarray(current_joint_pos, dtype=np.float32).reshape(ACTION_DIM).copy()
            if current_joint_pos is not None
            else None
        )
        self._ramp_start_pos = None
        self._ramp_start_time = None

    def check_attitude_safe(self, projected_gravity: np.ndarray) -> tuple[bool, str]:
        g = np.asarray(projected_gravity, dtype=np.float64).reshape(3)
        if not np.isfinite(g).all():
            return False, "non-finite projected gravity"
        # Level robot has projected_gravity = [0, 0, -1]. Tilt angle = acos(-gz).
        if float(-g[2]) < self._cos_max_tilt:
            tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-g[2])))))
            return False, f"robot tilt {tilt_deg:.1f} deg exceeds limit {self.cfg.max_tilt_deg:.1f} deg"
        return True, ""

    def compute_soft_start(
        self,
        now_s: float,
        current_joint_pos: np.ndarray,
        target_stand_pos: np.ndarray = DEFAULT_JOINT_POS,
    ) -> tuple[np.ndarray, bool]:
        """Linearly interpolate from initial pose to nominal standing pose over soft_start_duration_s."""
        cur = np.asarray(current_joint_pos, dtype=np.float32).reshape(ACTION_DIM)
        if self._ramp_start_pos is None or self._ramp_start_time is None:
            self._ramp_start_pos = cur.copy()
            self._ramp_start_time = float(now_s)
        dur = max(1e-3, float(self.cfg.soft_start_duration_s))
        alpha = min(1.0, max(0.0, (float(now_s) - self._ramp_start_time) / dur))
        cmd = self._ramp_start_pos + alpha * (np.asarray(target_stand_pos, dtype=np.float32) - self._ramp_start_pos)
        cmd = np.clip(cmd, self.cfg.lower_limits, self.cfg.upper_limits)
        self._last_cmd = cmd.copy()
        return cmd.astype(np.float32), (alpha >= 1.0)

    def filter_joint_target(
        self,
        raw_action: np.ndarray,
        default_joint_pos: np.ndarray = DEFAULT_JOINT_POS,
        action_scale: float = 0.25,
        current_joint_pos: np.ndarray | None = None,
    ) -> np.ndarray:
        """Apply action clip, 95% URDF bounds, and per-tick slew rate limit."""
        act = np.asarray(raw_action, dtype=np.float32).reshape(ACTION_DIM)
        if not np.isfinite(act).all():
            raise ValueError("non-finite raw action")
        act_clipped = np.clip(act, -self.cfg.action_clip, self.cfg.action_clip)
        target = np.asarray(default_joint_pos, dtype=np.float32).reshape(ACTION_DIM) + float(action_scale) * act_clipped
        target = np.clip(target, self.cfg.lower_limits, self.cfg.upper_limits)

        ref = self._last_cmd
        if ref is None and current_joint_pos is not None:
            ref = np.asarray(current_joint_pos, dtype=np.float32).reshape(ACTION_DIM)
        if ref is not None and self.cfg.max_joint_step_rad > 0.0:
            delta = np.clip(target - ref, -self.cfg.max_joint_step_rad, self.cfg.max_joint_step_rad)
            target = np.clip(ref + delta, self.cfg.lower_limits, self.cfg.upper_limits)

        self._last_cmd = target.copy()
        return target.astype(np.float32)
