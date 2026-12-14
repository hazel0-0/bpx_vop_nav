"""Hardware backend abstraction: Shadow (zero-actuation) vs Live (bpx_sdk.JointLevelControl)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .math_utils import projected_gravity_body, xyzw_to_wxyz
from .policy import ACTION_DIM, DEFAULT_JOINT_POS


@dataclass
class RobotProprioception:
    joint_pos: np.ndarray          # [12] rad in policy order (FL, FR, HL, HR)
    joint_vel: np.ndarray          # [12] rad/s in policy order
    imu_quat_wxyz: np.ndarray      # [4] w,x,y,z
    imu_omega_body: np.ndarray     # [3] rad/s
    projected_gravity: np.ndarray  # [3]
    timestamp_s: float
    from_hardware: bool


class ShadowJointBackend:
    """Zero-actuation backend for shadow/dry-run validation alongside SRU.

    Never opens any TCP/UDP connection to BPX, ensuring 100% isolation from bpx_adapter.
    """

    def __init__(self, default_joint_pos: np.ndarray = DEFAULT_JOINT_POS):
        self.default_joint_pos = np.asarray(default_joint_pos, dtype=np.float32).reshape(ACTION_DIM)
        self.connected = True
        self.last_command_sent: np.ndarray | None = None

    def connect(self) -> bool:
        self.connected = True
        return True

    def disconnect(self) -> None:
        self.connected = False

    def read_proprioception(
        self,
        now_s: float,
        odom_quat_wxyz: np.ndarray | None = None,
        odom_omega_body: np.ndarray | None = None,
    ) -> RobotProprioception:
        q_wxyz = (
            np.asarray(odom_quat_wxyz, dtype=np.float64).reshape(4)
            if odom_quat_wxyz is not None
            else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        )
        omega = (
            np.asarray(odom_omega_body, dtype=np.float32).reshape(3)
            if odom_omega_body is not None
            else np.zeros(3, dtype=np.float32)
        )
        return RobotProprioception(
            joint_pos=self.default_joint_pos.copy(),
            joint_vel=np.zeros(ACTION_DIM, dtype=np.float32),
            imu_quat_wxyz=q_wxyz,
            imu_omega_body=omega,
            projected_gravity=projected_gravity_body(q_wxyz),
            timestamp_s=now_s,
            from_hardware=False,
        )

    def send_joint_target(self, target_pos: np.ndarray, kp: float, kd: float) -> bool:
        # Shadow mode NEVER actuates hardware; only caches the computed command.
        self.last_command_sent = np.asarray(target_pos, dtype=np.float32).reshape(ACTION_DIM).copy()
        return True

    def send_zero_command(self) -> None:
        self.last_command_sent = None


class BpxLiveJointBackend:
    """Real BPX JointLevelControl backend (requires SRU/bpx_adapter stopped & DevelopingState)."""

    def __init__(
        self,
        robot_ip: str = "10.21.20.1",
        robot_state_port: int = 43897,
        joint_state_port: int = 43899,
        tcp_local_port: int = 0,
        state_rate_hz: int = 100,
        sdk_to_policy_order: list[int] | None = None,
    ):
        self.robot_ip = str(robot_ip)
        self.robot_state_port = int(robot_state_port)
        self.joint_state_port = int(joint_state_port)
        self.tcp_local_port = int(tcp_local_port)
        self.state_rate_hz = int(state_rate_hz)
        self.sdk_to_policy = list(sdk_to_policy_order or range(ACTION_DIM))
        if sorted(self.sdk_to_policy) != list(range(ACTION_DIM)):
            raise ValueError(f"sdk_to_policy_order must be a permutation of 0..11, got {self.sdk_to_policy}")
        self.policy_to_sdk = [0] * ACTION_DIM
        for p_idx, s_idx in enumerate(self.sdk_to_policy):
            self.policy_to_sdk[s_idx] = p_idx

        self._client = None
        self._last_seq: int | None = None
        self._last_rx_time: float = 0.0
        self._initialized_cmd = False

    def connect(self, timeout_s: float = 5.0) -> bool:
        import bpx_sdk

        client = bpx_sdk.JointLevelControl()
        client.setRobotIp(self.robot_ip)
        client.setRobotStateUploadPort(self.robot_state_port)
        client.setJointStateUploadPort(self.joint_state_port)
        client.setTcpLocalPort(self.tcp_local_port)
        client.setRobotStateUploadRate(self.state_rate_hz)
        if not client.connect():
            raise RuntimeError(f"bpx_sdk.JointLevelControl.connect() failed for {self.robot_ip}")
        self._client = client

        deadline = time.monotonic() + float(timeout_s)
        while not client.isConnected():
            if time.monotonic() >= deadline:
                self.disconnect()
                raise TimeoutError(f"Timed out waiting for JointLevelControl TCP connection to {self.robot_ip}")
            time.sleep(0.005)
        self._initialized_cmd = False
        return True

    def disconnect(self) -> None:
        if self._client is not None:
            try:
                self._client.setZeroJointCommand()
            except Exception:
                pass
            try:
                self._client.disconnect()
            except Exception:
                pass
            self._client = None
            self._initialized_cmd = False

    def read_proprioception(
        self,
        now_s: float,
        odom_quat_wxyz: np.ndarray | None = None,
        odom_omega_body: np.ndarray | None = None,
    ) -> RobotProprioception | None:
        if self._client is None or not self._client.isConnected():
            return None
        q_raw = self._client.getJointPositionHighRate()
        dq_raw = self._client.getJointVelocityHighRate()
        quat_raw = self._client.getImuQuatHighRate()
        omega_raw = self._client.getImuOmegaHighRate()
        seq = self._client.getJointStateSeqHighRate()
        if q_raw is None or dq_raw is None or quat_raw is None or omega_raw is None:
            return None
        if seq is not None and seq != self._last_seq:
            self._last_seq = int(seq)
            self._last_rx_time = now_s
        elif self._last_rx_time <= 0.0:
            self._last_rx_time = now_s

        q_policy = np.array([q_raw[i] for i in self.sdk_to_policy], dtype=np.float32)
        dq_policy = np.array([dq_raw[i] for i in self.sdk_to_policy], dtype=np.float32)
        quat_wxyz = xyzw_to_wxyz(quat_raw)
        omega_body = np.asarray(omega_raw, dtype=np.float32).reshape(3)
        return RobotProprioception(
            joint_pos=q_policy,
            joint_vel=dq_policy,
            imu_quat_wxyz=quat_wxyz,
            imu_omega_body=omega_body,
            projected_gravity=projected_gravity_body(quat_wxyz),
            timestamp_s=self._last_rx_time,
            from_hardware=True,
        )

    def send_joint_target(self, target_pos: np.ndarray, kp: float, kd: float) -> bool:
        if self._client is None or not self._client.isConnected():
            return False
        t_policy = np.asarray(target_pos, dtype=np.float32).reshape(ACTION_DIM)
        pos_sdk = [float(t_policy[i]) for i in self.policy_to_sdk]
        kp_sdk = [float(kp)] * ACTION_DIM
        kd_sdk = [float(kd)] * ACTION_DIM
        vel_sdk = [0.0] * ACTION_DIM
        tff_sdk = [0.0] * ACTION_DIM
        ok = bool(self._client.setJointCommand(kp_sdk, pos_sdk, kd_sdk, vel_sdk, tff_sdk))
        if ok:
            self._initialized_cmd = True
        return ok

    def send_zero_command(self) -> None:
        if self._client is not None:
            try:
                self._client.setZeroJointCommand()
            except Exception:
                pass
