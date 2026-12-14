"""BPX task configuration with the upstream navigation observations and rewards."""

import math

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import MultiMeshRayCaster, MultiMeshRayCasterCfg, MultiMeshRayCasterCameraCfg
from isaaclab.sensors.ray_caster import patterns
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from assets import mdp
from assets.raycaster import BpxHorizontalMultiMeshRayCaster, bpx_lidar_ranges, bpx_lidar_ranges_torso
from assets.robot.bpx import BPX_CFG, JOINT_NAMES
from envs.go2.nav_env_cfg import (
    EventsCfg,
    Go2EnvCfg,
    RewardsCfg,
    SceneCfg,
    TerminationsCfg,
)


# This enclosing proxy covers the torso collision boxes (0.298 m radius) and the
# nominal leg stance (0.294 m), with 52 mm margin for feet and motion between ticks.
BPX_COLLISION_PROXY_RADIUS_M = 0.35
UP_LIDAR = dict(x=0.255, y=0.0, z=0.075, roll=0.0, pitch=23.0, yaw=0.0)
UP_IMU = dict(x=0.2824, y=0.0233, z=0.0387, roll=0.0, pitch=23.0, yaw=0.0)
REALSENSE = dict(x=0.26, y=0.0, z=0.015, roll=0.0, pitch=20.0, yaw=0.0)


@configclass
class BpxSceneCfg(SceneCfg):
    robot = BPX_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    lidar = MultiMeshRayCasterCfg(
        class_type=BpxHorizontalMultiMeshRayCaster,
        prim_path="{ENV_REGEX_NS}/Robot/torso", ray_alignment="base", max_distance=6.0,
        offset=MultiMeshRayCasterCfg.OffsetCfg(
            pos=(UP_LIDAR["x"], UP_LIDAR["y"], UP_LIDAR["z"]),
            rot=(math.cos(math.radians(UP_LIDAR["pitch"]) / 2), 0.0,
                 math.sin(math.radians(UP_LIDAR["pitch"]) / 2), 0.0),
        ),
        pattern_cfg=patterns.LidarPatternCfg(
            channels=1, vertical_fov_range=(0.0, 0.0),
            horizontal_fov_range=(-180.0, 180.0),
            # The pinned pattern uses linspace and drops one duplicated 360-degree endpoint.
            horizontal_res=8.9,
        ),
        mesh_prim_paths=["/World/ground"],
    )
    ray_caster = MultiMeshRayCasterCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso", ray_alignment="base", max_distance=6.0,
        offset=MultiMeshRayCasterCameraCfg.OffsetCfg(
            pos=(REALSENSE["x"], REALSENSE["y"], REALSENSE["z"]),
            rot=(math.cos(math.radians(REALSENSE["pitch"]) / 2), 0.0,
                 math.sin(math.radians(REALSENSE["pitch"]) / 2), 0.0),
            convention="world",
        ),
        pattern_cfg=patterns.PinholeCameraPatternCfg(
            height=12, width=14, focal_length=1.0,
            horizontal_aperture=1.8979291334297592,
            vertical_aperture=1.108618102905538,
            horizontal_aperture_offset=0.0, vertical_aperture_offset=0.0,
        ),
        data_types=["distance_to_image_plane"],
        depth_clipping_behavior="max",
        mesh_prim_paths=["/World/ground"],
    )


@configclass
class BpxActionsCfg:
    joint_position = mdp.JointPositionActionCfg(
        asset_name="robot", joint_names=list(JOINT_NAMES), preserve_order=True,
        scale=0.25, use_default_offset=True,
    )


@configclass
class BpxObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        angular_velocity = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        gravity = ObsTerm(func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        goal = ObsTerm(func=mdp.generated_commands, params={"command_name": "goal"})
        timer = ObsTerm(func=mdp.episode_time_left, params={"command_name": "goal"})
        joint_positions = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(JOINT_NAMES), preserve_order=True)},
            noise=Unoise(n_min=-0.01, n_max=0.01),
        )
        joint_velocities = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(JOINT_NAMES), preserve_order=True)},
            scale=0.2,
            noise=Unoise(n_min=-1.5, n_max=1.5),
        )
        actions = ObsTerm(func=mdp.last_action)
        lidar = ObsTerm(func=bpx_lidar_ranges, params={"sensor_cfg": SceneEntityCfg("lidar")})
        depth = ObsTerm(func=mdp.optical_depth_image, params={"sensor_cfg": SceneEntityCfg("ray_caster")})

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class CriticCfg(PolicyCfg):
        def __post_init__(self):
            super().__post_init__()
            self.enable_corruption = False

    policy = PolicyCfg()
    critic = CriticCfg()


@configclass
class BpxTerminationsCfg(TerminationsCfg):
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="torso"), "threshold": 1.0},
    )


@configclass
class BpxEventsCfg(EventsCfg):
    base_mass: EventTerm = EventsCfg().base_mass.replace(
        params={"asset_cfg": SceneEntityCfg("robot", body_names="torso"),
                "mass_distribution_params": (-1.5, 1.5), "operation": "add", "recompute_inertia": True}
    )


@configclass
class BpxRewardsCfg(RewardsCfg):
    collision = RewTerm(
        func=mdp.undesired_contacts, weight=-100.0,
        params={"threshold": 0.1,
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_thigh_link", ".*_calf_link"])},
    )
    hip_posture_front = RewTerm(
        func=mdp.joint_deviation_l1, weight=-3.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["fl_hip_roll_joint", "fr_hip_roll_joint"])},
    )
    hip_posture_rear = RewTerm(
        func=mdp.joint_deviation_l1, weight=-7.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=["hl_hip_roll_joint", "hr_hip_roll_joint"])},
    )
    feet_collision = RewTerm(
        func=mdp.feet_collision, weight=-100.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_toe_link")},
    )
    airborne = RewTerm(
        func=mdp.airborne, weight=-20.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_toe_link")},
    )


@configclass
class BpxEnvCfg(Go2EnvCfg):
    scene = BpxSceneCfg(num_envs=4096, env_spacing=12.0, replicate_physics=False)
    actions = BpxActionsCfg()
    observations = BpxObservationsCfg()
    rewards = BpxRewardsCfg()
    terminations = BpxTerminationsCfg()
    events = BpxEventsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.decimation = 4
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.lidar.update_period = self.decimation * self.sim.dt
        self.scene.ray_caster.update_period = self.decimation * self.sim.dt


@configclass
class BpxPlayEnvCfg(BpxEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.observations.policy.enable_corruption = False


@configclass
class BpxTorsoObservationsCfg:
    @configclass
    class PolicyCfg(BpxObservationsCfg.PolicyCfg):
        lidar = ObsTerm(func=bpx_lidar_ranges_torso, params={"sensor_cfg": SceneEntityCfg("lidar")})

    @configclass
    class CriticCfg(PolicyCfg):
        def __post_init__(self):
            super().__post_init__()
            self.enable_corruption = False

    policy = PolicyCfg()
    critic = CriticCfg()


@configclass
class BpxTorsoEnvCfg(BpxEnvCfg):
    observations = BpxTorsoObservationsCfg()


@configclass
class BpxTorsoPlayEnvCfg(BpxTorsoEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.observations.policy.enable_corruption = False


# --- Single-factor Stage 1 ablations ---


@configclass
class BpxLidar0SceneCfg(BpxSceneCfg):
    """Ablation 1: level LiDAR mount (pitch 0 deg, yaw-aligned native MultiMeshRayCaster)."""

    lidar = MultiMeshRayCasterCfg(
        class_type=MultiMeshRayCaster,
        prim_path="{ENV_REGEX_NS}/Robot/torso", ray_alignment="yaw", max_distance=6.0,
        offset=MultiMeshRayCasterCfg.OffsetCfg(
            pos=(UP_LIDAR["x"], UP_LIDAR["y"], UP_LIDAR["z"]),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
        pattern_cfg=patterns.LidarPatternCfg(
            channels=1, vertical_fov_range=(0.0, 0.0),
            horizontal_fov_range=(-180.0, 180.0),
            horizontal_res=8.9,
        ),
        mesh_prim_paths=["/World/ground"],
    )


@configclass
class BpxLidar0EnvCfg(BpxEnvCfg):
    scene = BpxLidar0SceneCfg(num_envs=4096, env_spacing=12.0, replicate_physics=False)


@configclass
class BpxLidar0PlayEnvCfg(BpxLidar0EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.observations.policy.enable_corruption = False


@configclass
class BpxCam10SceneCfg(BpxSceneCfg):
    """Ablation 2: depth camera downward pitch 10 deg (matching Go2) instead of 20 deg."""

    ray_caster = MultiMeshRayCasterCameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/torso", ray_alignment="base", max_distance=6.0,
        offset=MultiMeshRayCasterCameraCfg.OffsetCfg(
            pos=(REALSENSE["x"], REALSENSE["y"], REALSENSE["z"]),
            rot=(math.cos(math.radians(10.0) / 2), 0.0,
                 math.sin(math.radians(10.0) / 2), 0.0),
            convention="world",
        ),
        pattern_cfg=patterns.PinholeCameraPatternCfg(
            height=12, width=14, focal_length=1.0,
            horizontal_aperture=1.8979291334297592,
            vertical_aperture=1.108618102905538,
            horizontal_aperture_offset=0.0, vertical_aperture_offset=0.0,
        ),
        data_types=["distance_to_image_plane"],
        depth_clipping_behavior="max",
        mesh_prim_paths=["/World/ground"],
    )


@configclass
class BpxCam10EnvCfg(BpxEnvCfg):
    scene = BpxCam10SceneCfg(num_envs=4096, env_spacing=12.0, replicate_physics=False)


@configclass
class BpxCam10PlayEnvCfg(BpxCam10EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.observations.policy.enable_corruption = False


@configclass
class BpxTunedRewardsCfg(BpxRewardsCfg):
    """Ablation 3: reward parameters tailored to BPX speed & actuator envelope."""

    forward_progress = RewTerm(func=mdp.goal_velocity_agility, weight=10.0)
    joint_velocity_limits = RewTerm(func=mdp.joint_vel_limits, weight=-20.0, params={"soft_ratio": 0.95})
    torque_limits = RewTerm(
        func=mdp.torque_soft_limits, weight=-20.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "soft_limit": 0.95},
    )


@configclass
class BpxBpxRewEnvCfg(BpxEnvCfg):
    rewards = BpxTunedRewardsCfg()


@configclass
class BpxBpxRewPlayEnvCfg(BpxBpxRewEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.observations.policy.enable_corruption = False


@configclass
class BpxCam10BpxRewEnvCfg(BpxEnvCfg):
    """Combined Stage 1: depth camera downward pitch 10 deg + BPX-tuned reward parameters."""

    scene = BpxCam10SceneCfg(num_envs=4096, env_spacing=12.0, replicate_physics=False)
    rewards = BpxTunedRewardsCfg()


@configclass
class BpxCam10BpxRewPlayEnvCfg(BpxCam10BpxRewEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.observations.policy.enable_corruption = False


@configclass
class BpxAgil25RewardsCfg(BpxRewardsCfg):
    """Only lower basic_agility max_speed from 4.5 to 2.5 m/s (keep 105-deg cone and actuator soft limits)."""

    forward_progress = RewTerm(func=mdp.basic_agility, weight=10.0, params={"max_speed": 2.5})


@configclass
class BpxAgil25EnvCfg(BpxEnvCfg):
    rewards = BpxAgil25RewardsCfg()


@configclass
class BpxAgil25PlayEnvCfg(BpxAgil25EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.observations.policy.enable_corruption = False


@configclass
class BpxTorsoCam10EnvCfg(BpxEnvCfg):
    """Combined Stage 1: torso-reprojected LiDAR + 10-deg depth camera."""

    scene = BpxCam10SceneCfg(num_envs=4096, env_spacing=12.0, replicate_physics=False)
    observations = BpxTorsoObservationsCfg()


@configclass
class BpxTorsoCam10PlayEnvCfg(BpxTorsoCam10EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.observations.policy.enable_corruption = False


@configclass
class BpxLidar0Cam10SceneCfg(BpxCam10SceneCfg):
    """Combined scene: level 0-deg LiDAR mount + 10-deg depth camera."""

    lidar = MultiMeshRayCasterCfg(
        class_type=MultiMeshRayCaster,
        prim_path="{ENV_REGEX_NS}/Robot/torso", ray_alignment="yaw", max_distance=6.0,
        offset=MultiMeshRayCasterCfg.OffsetCfg(
            pos=(UP_LIDAR["x"], UP_LIDAR["y"], UP_LIDAR["z"]),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
        pattern_cfg=patterns.LidarPatternCfg(
            channels=1, vertical_fov_range=(0.0, 0.0),
            horizontal_fov_range=(-180.0, 180.0),
            horizontal_res=8.9,
        ),
        mesh_prim_paths=["/World/ground"],
    )


@configclass
class BpxTorsoLidar0Cam10EnvCfg(BpxEnvCfg):
    """Combined Stage 1: torso-reprojected LiDAR + 0-deg LiDAR mount + 10-deg depth camera."""

    scene = BpxLidar0Cam10SceneCfg(num_envs=4096, env_spacing=12.0, replicate_physics=False)
    observations = BpxTorsoObservationsCfg()


@configclass
class BpxTorsoLidar0Cam10PlayEnvCfg(BpxTorsoLidar0Cam10EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.observations.policy.enable_corruption = False


@configclass
class BpxTorsoLidar0Cam10Agil25EnvCfg(BpxTorsoLidar0Cam10EnvCfg):
    """Combined Stage 1: torso + 0-deg LiDAR + 10-deg camera + basic_agility(max_speed=2.5)."""

    rewards = BpxAgil25RewardsCfg()


@configclass
class BpxTorsoLidar0Cam10Agil25PlayEnvCfg(BpxTorsoLidar0Cam10Agil25EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 64
        self.observations.policy.enable_corruption = False
