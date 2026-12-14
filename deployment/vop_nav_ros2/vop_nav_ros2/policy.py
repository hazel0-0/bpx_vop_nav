"""ONNX Runtime inference engine and 977-dim observation builder for BPX VOP-Nav V2."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .lidar import OnlineVopHistoryBuffer, ScanFrame
from .math_utils import rot_world_to_heading_2d, wrap_to_pi


OBS_DIM = 977
ACTION_DIM = 12
DEFAULT_JOINT_POS = np.array(
    [
        -0.1, 0.8, -1.4,
         0.1, 0.8, -1.4,
        -0.1, 0.8, -1.4,
         0.1, 0.8, -1.4,
    ],
    dtype=np.float32,
)
ACTION_SCALE = 0.25
JOINT_VEL_SCALE = 0.2
EPISODE_LENGTH_S = 9.0
VOP_MAX_SPEED_MPS = 4.5


@dataclass
class PolicyInferenceResult:
    raw_action: np.ndarray         # [12] float32 raw actor output
    target_joint_pos: np.ndarray   # [12] float32 default_joint_pos + 0.25 * raw_action
    vop_intervals: np.ndarray      # [360, 2] float32 in m/s
    vop_ready: bool
    vop_ms: float
    actor_ms: float
    obs_norm: float
    vop_nonempty_ratio: float
    vop_mean_max_speed: float


class VopNavV2Policy:
    """Runs Stage 2 VOP-Net V2 + Stage 3 VOP-Nav V2 Actor via ONNX Runtime CPU."""

    def __init__(
        self,
        vop_onnx_path: str | Path,
        actor_onnx_path: str | Path,
        manifest_path: str | Path | None = None,
        intra_op_threads: int = 2,
    ):
        self.vop_onnx_path = Path(vop_onnx_path).expanduser().resolve()
        self.actor_onnx_path = Path(actor_onnx_path).expanduser().resolve()
        if not self.vop_onnx_path.is_file():
            raise FileNotFoundError(f"VOP-Net ONNX not found: {self.vop_onnx_path}")
        if not self.actor_onnx_path.is_file():
            raise FileNotFoundError(f"VOP-Nav Actor ONNX not found: {self.actor_onnx_path}")

        self.manifest: dict = {}
        if manifest_path is not None and Path(manifest_path).is_file():
            self.manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))

        self.default_joint_pos = np.asarray(
            self.manifest.get("default_joint_pos", DEFAULT_JOINT_POS),
            dtype=np.float32,
        ).reshape(ACTION_DIM)
        self.action_scale = float(self.manifest.get("action_scale", ACTION_SCALE))
        self.episode_length_s = float(self.manifest.get("episode_length_s", EPISODE_LENGTH_S))
        vop_cfg = self.manifest.get("vop_net", {})
        input_cfg = vop_cfg.get("input_config", {})
        model_cfg = vop_cfg.get("model_config", {})
        self.history_stride = int(input_cfg.get("history_stride", 5))
        self.history_frames = int(input_cfg.get("history", 5))
        self.vop_maximum = float(model_cfg.get("maximum", VOP_MAX_SPEED_MPS))

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = max(1, int(intra_op_threads))
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.vop_sess = ort.InferenceSession(
            str(self.vop_onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.actor_sess = ort.InferenceSession(
            str(self.actor_onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.vop_in_name = self.vop_sess.get_inputs()[0].name
        self.actor_in_name = self.actor_sess.get_inputs()[0].name

        self.vop_buffer = OnlineVopHistoryBuffer(
            history_stride=self.history_stride,
            history_frames=self.history_frames,
            maximum_speed=self.vop_maximum,
        )
        self.last_action = np.zeros((ACTION_DIM,), dtype=np.float32)
        self.last_intervals = self.vop_buffer.default_intervals.copy()

    def reset(self) -> None:
        self.vop_buffer.reset()
        self.last_action.fill(0.0)
        self.last_intervals = self.vop_buffer.default_intervals.copy()

    def build_observation(
        self,
        ang_vel_body: np.ndarray,
        projected_gravity: np.ndarray,
        goal_heading_xy_yaw: np.ndarray,
        remaining_time_s: float,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        last_action: np.ndarray,
        lidar_ranges_40: np.ndarray,
        depth_flat_168: np.ndarray,
        lin_vel_heading: np.ndarray,
        vop_intervals_360x2: np.ndarray,
    ) -> np.ndarray:
        """Assemble the exact 977-dim float32 VOP-Nav V2 observation vector."""
        obs = np.empty((1, OBS_DIM), dtype=np.float32)
        obs[0, 0:3] = np.asarray(ang_vel_body, dtype=np.float32).reshape(3)
        obs[0, 3:6] = np.asarray(projected_gravity, dtype=np.float32).reshape(3)
        obs[0, 6:9] = np.asarray(goal_heading_xy_yaw, dtype=np.float32).reshape(3)
        obs[0, 9] = float(remaining_time_s) / self.episode_length_s
        obs[0, 10:22] = np.asarray(joint_pos, dtype=np.float32).reshape(12) - self.default_joint_pos
        obs[0, 22:34] = np.asarray(joint_vel, dtype=np.float32).reshape(12) * JOINT_VEL_SCALE
        obs[0, 34:46] = np.asarray(last_action, dtype=np.float32).reshape(12)
        obs[0, 46:86] = np.clip(np.asarray(lidar_ranges_40, dtype=np.float32).reshape(40), 0.12, 6.0)
        obs[0, 86:254] = np.clip(np.asarray(depth_flat_168, dtype=np.float32).reshape(168), 0.12, 6.0)
        obs[0, 254:257] = np.asarray(lin_vel_heading, dtype=np.float32).reshape(3)
        obs[0, 257:977] = (
            np.asarray(vop_intervals_360x2, dtype=np.float32).reshape(720) / self.vop_maximum
        )
        if not np.isfinite(obs).all():
            raise FloatingPointError("non-finite values in VOP-Nav V2 observation vector")
        return obs

    def step(
        self,
        *,
        ang_vel_body: np.ndarray,
        projected_gravity: np.ndarray,
        robot_pos_xy_w: np.ndarray,
        robot_quat_wxyz: np.ndarray,
        robot_yaw: float,
        lin_vel_heading: np.ndarray,
        goal_pos_xy_w: np.ndarray,
        goal_yaw_w: float,
        remaining_time_s: float,
        joint_pos: np.ndarray,
        joint_vel: np.ndarray,
        scan_frame: ScanFrame,
        depth_flat_168: np.ndarray,
    ) -> PolicyInferenceResult:
        # 1. Update 5-frame torso-ego-compensated LiDAR history and run VOP-Net V2 if ready
        t0 = time.perf_counter()
        history = self.vop_buffer.push_and_build_history(scan_frame, robot_pos_xy_w, robot_quat_wxyz)
        if history is not None:
            vop_out = self.vop_sess.run(None, {self.vop_in_name: history})[0]
            if not np.isfinite(vop_out).all():
                raise FloatingPointError("non-finite VOP-Net V2 output")
            self.last_intervals = np.asarray(vop_out[0], dtype=np.float32)
            vop_ready = True
        else:
            vop_ready = False
        vop_ms = (time.perf_counter() - t0) * 1000.0

        # 2. Compute goal in heading frame: [dx_h, dy_h, wrap_to_pi(goal_yaw - robot_yaw)]
        disp_w = np.asarray(goal_pos_xy_w, dtype=np.float64).reshape(2) - np.asarray(robot_pos_xy_w, dtype=np.float64).reshape(2)
        goal_h_xy = rot_world_to_heading_2d(disp_w, robot_yaw)
        yaw_err = wrap_to_pi(float(goal_yaw_w) - float(robot_yaw))
        goal_cmd = np.array([goal_h_xy[0], goal_h_xy[1], yaw_err], dtype=np.float32)

        # 3. Assemble 977-dim observation and run VOP-Nav V2 Actor
        obs = self.build_observation(
            ang_vel_body=ang_vel_body,
            projected_gravity=projected_gravity,
            goal_heading_xy_yaw=goal_cmd,
            remaining_time_s=remaining_time_s,
            joint_pos=joint_pos,
            joint_vel=joint_vel,
            last_action=self.last_action,
            lidar_ranges_40=scan_frame.sensor_ranges,
            depth_flat_168=depth_flat_168,
            lin_vel_heading=lin_vel_heading,
            vop_intervals_360x2=self.last_intervals,
        )

        t1 = time.perf_counter()
        act_out = self.actor_sess.run(None, {self.actor_in_name: obs})[0]
        actor_ms = (time.perf_counter() - t1) * 1000.0
        if not np.isfinite(act_out).all():
            raise FloatingPointError("non-finite VOP-Nav V2 actor output")

        raw_action = np.asarray(act_out[0], dtype=np.float32).reshape(ACTION_DIM)
        self.last_action = raw_action.copy()
        target_joint_pos = self.default_joint_pos + self.action_scale * raw_action

        nonempty = self.last_intervals[:, 1] > 1e-4
        vop_nonempty_ratio = float(np.mean(nonempty))
        vop_mean_max_speed = float(np.mean(self.last_intervals[:, 1]))

        return PolicyInferenceResult(
            raw_action=raw_action,
            target_joint_pos=target_joint_pos.astype(np.float32),
            vop_intervals=self.last_intervals.copy(),
            vop_ready=vop_ready,
            vop_ms=vop_ms,
            actor_ms=actor_ms,
            obs_norm=float(np.linalg.norm(obs)),
            vop_nonempty_ratio=vop_nonempty_ratio,
            vop_mean_max_speed=vop_mean_max_speed,
        )
