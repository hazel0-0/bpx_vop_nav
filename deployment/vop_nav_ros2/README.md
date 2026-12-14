# BPX VOP-Nav V2 实机部署指南（与 SRU 栈零冲突隔离版）

本工作区（`~/vop_nav_ws`）为 **BPX VOP-Nav V2** 的独立 ROS 2 部署包，采用 **ONNX Runtime CPU** 推理（不依赖 PyTorch），与现有 **SRU 策略栈**（`~/sru_policy_ws`、`~/robot_deploy` 及 5 个 `systemd` 自启服务）**完全物理隔离**。

## 1. 模型与版本契约

- **Stage 2 VOP-Net V2**：`~/vop_nav_ws/models/vop_net_v2.onnx`（来源：`20261208_bpx_joint6000_vop50_v2/checkpoints/best.pt`，5 帧跨步 `stride=5` 躯干重投影自运动补偿，输出 360° 安全速度区间 `[0, 4.5] m/s`）
- **Stage 3 VOP-Nav V2 Actor**：`~/vop_nav_ws/models/vop_nav_v2_actor.onnx`（来源：`20261208_bpx-vopnav-v2-warmstart/model_6000.pt`，977 维观测 → 12 维直接关节位置偏移 `default_joint_pos + 0.25 * action`，50 Hz，`kp=30.0, kd=1.0`）
- **哈希与契约清单**：`~/vop_nav_ws/models/model_manifest.json`

## 2. 与 SRU 部署的零冲突保证

1. **目录与工作区独立**：全部文件位于 `~/vop_nav_ws/`，未改动 `~/sru_policy_ws/`、`~/robot_deploy/` 或任何 SRU 配置文件。
2. **不开机自启**：不注册 `systemd` 自启服务，重启机器人仍默认进入原有 SRU 栈。
3. **话题隔离**：仅只读订阅已有传感器话题（`/camera/camera/depth/image_rect_raw`、`/camera/camera/depth/camera_info`、`/livox/lidar`、`/sru/odometry` 或影子模式回退 `/odom`），所有输出与目标仅使用 `/vop_nav/*` 命名空间。
4. **默认 Shadow 模式**：不连接 `bpx_sdk`、不下发任何关节指令，可在 SRU 全部 5 个服务运行时安全并跑。

---

## 3. 日常使用方式

### A. Shadow 影子模式（默认安全，可在 SRU 运行时直接验证，不需雷达亦可跑通推理）

```bash
# 终端 1：启动 VOP-Nav V2 影子推理节点（零执行，安全并跑）
~/vop_nav_ws/src/vop_nav_ros2/scripts/run_shadow.sh

# 终端 2：发送相对目标（心跳租约 2s，Ctrl+C 自动取消）
source ~/vop_nav_ws/src/vop_nav_ros2/scripts/ros_env.sh
ros2 run vop_nav_ros2 vop_nav_goal --forward 2.0 --left 0.0 --deadline 8.0

# 终端 3：查看实时状态与延迟
source ~/vop_nav_ws/src/vop_nav_ros2/scripts/ros_env.sh
ros2 topic echo /vop_nav/status --no-daemon
```

> 当 Mid-360 雷达尚未接通时，Shadow 模式会在 `/vop_nav/status` 中明确标记 `"lidar_fresh": false, "lidar_source": "shadow_clear_fallback"`，并使用实时 RealSense 深度与 `/odom` 跑通完整 50 Hz VOP-Net V2 + Actor V2 ONNX 推理链；接通雷达后会自动切为 `"lidar_source": "livox"` 与 `"odom_source": "primary"`（FAST-LIO2 `/sru/odometry`）。

### B. Live 真机 12 关节控制模式（仅在雷达 + FAST-LIO2 + BPX `DevelopingState` 就绪后手动开启）

> **⚠️ 重要互斥与安全前提**：
> 1. VOP-Nav V2 为 **50 Hz 12 关节直接位置控制**（`bpx_sdk.JointLevelControl`），与 SRU 使用的 `bpx_adapter`（`MotionLevelControl`）互斥。
> 2. 必须已接通 Mid-360 雷达（`10.21.20.100`）、`/livox/lidar` 与 `/sru/odometry` 持续刷新，且 BPX 底盘已切换至 **`DevelopingState`**。
> 3. Live 节点内置：2 秒软启动站姿插值、URDF 95% 关节限位、单步增量限幅、45° 倾倒急停、2 秒目标租约超时保护。
> 4. 首次实机落地前，建议先吊起机器人确认 12 关节顺序（`config/vop_nav_live.yaml` 中 `sdk_to_policy_joint_order`）。

使用互斥切换脚本启动（自动停 `sru-control` 与 `lightnav-bpx-stack`，保留传感器服务；`Ctrl+C` 退出时自动恢复 SRU）：

```bash
~/vop_nav_ws/src/vop_nav_ros2/scripts/switch_to_vop_nav_live.sh --i-understand-joint-control
```

在另一终端发送目标：

```bash
source ~/vop_nav_ws/src/vop_nav_ros2/scripts/ros_env.sh
ros2 run vop_nav_ros2 vop_nav_goal --forward 1.5 --left 0.0 --deadline 8.0
```

### C. 一键确保恢复 SRU 栈

```bash
~/vop_nav_ws/src/vop_nav_ros2/scripts/restore_sru.sh
```

## 4. 一键实机影子自检

```bash
source ~/vop_nav_ws/src/vop_nav_ros2/scripts/ros_env.sh
python3 ~/vop_nav_ws/src/vop_nav_ros2/tools/smoke_shadow_jetson.py
```
