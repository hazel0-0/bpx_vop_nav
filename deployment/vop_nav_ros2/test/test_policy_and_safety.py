"""Unit tests for ONNX VOP-Nav V2 policy pipeline and joint safety gate."""

from __future__ import annotations

from pathlib import Path
import math
import numpy as np
import pytest

from vop_nav_ros2.lidar import Mid360ScanProjector
from vop_nav_ros2.math_utils import projected_gravity_body
from vop_nav_ros2.policy import DEFAULT_JOINT_POS, VopNavV2Policy
from vop_nav_ros2.safety import JointSafetyGate, SafetyConfig, URDF_SOFT95_LOWER, URDF_SOFT95_UPPER


def _find_exported_models() -> Path | None:
    candidates = [
        Path(__file__).resolve().parents[3] / "exports/deploy_vop_nav_v2/models",
        Path("/home/wheeltec/vop_nav_ws/models"),
    ]
    for c in candidates:
        if (c / "vop_net_v2.onnx").is_file() and (c / "vop_nav_v2_actor.onnx").is_file():
            return c
    return None


def test_projected_gravity_level_and_tilted():
    g_level = projected_gravity_body([1.0, 0.0, 0.0, 0.0])
    assert np.allclose(g_level, [0.0, 0.0, -1.0], atol=1e-6)
    # 30 deg nose-down pitch
    pitch = math.radians(30.0)
    q_pitch = [math.cos(pitch / 2), 0.0, math.sin(pitch / 2), 0.0]
    g_pitch = projected_gravity_body(q_pitch)
    assert g_pitch[0] == pytest.approx(0.5, abs=1e-5)
    assert g_pitch[2] == pytest.approx(-math.cos(pitch), abs=1e-5)


def test_safety_gate_limits_slew_and_tilt():
    gate = JointSafetyGate(SafetyConfig(max_joint_step_rad=0.1, soft_start_duration_s=2.0, max_tilt_deg=45.0))

    # Tilt check
    ok, _ = gate.check_attitude_safe(np.array([0.0, 0.0, -1.0]))
    assert ok
    ok_tilted, reason = gate.check_attitude_safe(np.array([0.8, 0.0, -0.6]))
    assert not ok_tilted and "tilt" in reason

    # Soft start ramp
    init_q = np.zeros(12, dtype=np.float32)
    cmd0, done0 = gate.compute_soft_start(10.0, init_q, DEFAULT_JOINT_POS)
    assert not done0 and np.allclose(cmd0, np.clip(init_q, URDF_SOFT95_LOWER, URDF_SOFT95_UPPER))
    cmd_mid, done_mid = gate.compute_soft_start(11.0, init_q, DEFAULT_JOINT_POS)
    assert not done_mid
    cmd_end, done_end = gate.compute_soft_start(12.0, init_q, DEFAULT_JOINT_POS)
    assert done_end and np.allclose(cmd_end, DEFAULT_JOINT_POS)

    # Slew rate and URDF limits
    huge_action = np.full(12, 100.0, dtype=np.float32)
    filtered = gate.filter_joint_target(huge_action, DEFAULT_JOINT_POS, 0.25)
    assert np.all(filtered >= URDF_SOFT95_LOWER - 1e-6)
    assert np.all(filtered <= URDF_SOFT95_UPPER + 1e-6)
    assert np.max(np.abs(filtered - DEFAULT_JOINT_POS)) <= 0.1 + 1e-6


def test_onnx_vop_nav_v2_end_to_end_25_steps():
    model_dir = _find_exported_models()
    if model_dir is None:
        pytest.skip("Exported ONNX models not found")

    policy = VopNavV2Policy(
        vop_onnx_path=model_dir / "vop_net_v2.onnx",
        actor_onnx_path=model_dir / "vop_nav_v2_actor.onnx",
        manifest_path=model_dir / "model_manifest.json",
    )
    proj = Mid360ScanProjector()
    pos = np.array([0.0, 0.0], dtype=np.float64)
    quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    depth = np.full((168,), 3.0, dtype=np.float32)
    scan = proj.make_clear_frame(pos, quat)

    res = None
    for tick in range(25):
        res = policy.step(
            ang_vel_body=np.zeros(3, dtype=np.float32),
            projected_gravity=np.array([0.0, 0.0, -1.0], dtype=np.float32),
            robot_pos_xy_w=pos,
            robot_quat_wxyz=quat,
            robot_yaw=0.0,
            lin_vel_heading=np.zeros(3, dtype=np.float32),
            goal_pos_xy_w=np.array([4.0, 0.0], dtype=np.float64),
            goal_yaw_w=0.0,
            remaining_time_s=8.0 - tick * 0.02,
            joint_pos=DEFAULT_JOINT_POS,
            joint_vel=np.zeros(12, dtype=np.float32),
            scan_frame=scan,
            depth_flat_168=depth,
        )
        assert res.raw_action.shape == (12,)
        assert np.isfinite(res.raw_action).all()
        assert np.isfinite(res.target_joint_pos).all()
        assert res.vop_ready == (tick >= 20)

    assert res is not None and res.vop_ready
    assert res.vop_intervals.shape == (360, 2)
    assert res.vop_mean_max_speed > 0.1
