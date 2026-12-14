from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from assets import mdp
from .nav_env_cfg import (
    BpxCam10SceneCfg,
    BpxEnvCfg,
    BpxLidar0Cam10SceneCfg,
    BpxObservationsCfg,
    BpxRewardsCfg,
    BpxTorsoObservationsCfg,
)


@configclass
class BpxVOPObservationsCfg:
    @configclass
    class PolicyCfg(BpxObservationsCfg.PolicyCfg):
        linear_velocity = ObsTerm(func=mdp.heading_linear_velocity)
        safe_velocities = ObsTerm(func=mdp.vop_intervals)

    @configclass
    class CriticCfg(PolicyCfg):
        def __post_init__(self):
            super().__post_init__()
            self.enable_corruption = False

    policy = PolicyCfg()
    critic = CriticCfg()


@configclass
class BpxVOPRewardsCfg(BpxRewardsCfg):
    vo_velocity = RewTerm(func=mdp.vop_velocity_reward, weight=1.0)


@configclass
class BpxVOPNavEnvCfg(BpxEnvCfg):
    vop_checkpoint: str = ""
    observations = BpxVOPObservationsCfg()
    rewards = BpxVOPRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.rewards.forward_progress.weight = 15.0


@configclass
class BpxVOPPlayEnvCfg(BpxVOPNavEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.curriculum.navigation.level = 5
        self.observations.policy.enable_corruption = False


@configclass
class BpxVOPV2RewardsCfg(BpxRewardsCfg):
    forward_progress = RewTerm(func=mdp.goal_velocity_agility, weight=10.0)
    vo_velocity = RewTerm(func=mdp.vop_velocity_reward, weight=6.0)


@configclass
class BpxVOPNavV2EnvCfg(BpxEnvCfg):
    """Stage 3 VOP-Nav with goal-projected progress and strengthened VO safety reward."""

    vop_checkpoint: str = ""
    observations = BpxVOPObservationsCfg()
    rewards = BpxVOPV2RewardsCfg()


@configclass
class BpxVOPPlayV2EnvCfg(BpxVOPNavV2EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.curriculum.navigation.level = 5
        self.observations.policy.enable_corruption = False


@configclass
class BpxVOPNavV3EnvCfg(BpxVOPNavV2EnvCfg):
    """Stage 3 VOP-Nav V3: 10-deg depth camera + V2 goal-projected progress & strengthened VO safety reward."""

    scene = BpxCam10SceneCfg(num_envs=4096, env_spacing=12.0, replicate_physics=False)


@configclass
class BpxVOPPlayV3EnvCfg(BpxVOPNavV3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.curriculum.navigation.level = 5
        self.observations.policy.enable_corruption = False


@configclass
class BpxVOPTorsoObservationsCfg:
    @configclass
    class PolicyCfg(BpxTorsoObservationsCfg.PolicyCfg):
        linear_velocity = ObsTerm(func=mdp.heading_linear_velocity)
        safe_velocities = ObsTerm(func=mdp.vop_intervals)

    @configclass
    class CriticCfg(PolicyCfg):
        def __post_init__(self):
            super().__post_init__()
            self.enable_corruption = False

    policy = PolicyCfg()
    critic = CriticCfg()


@configclass
class BpxVOPNavV4EnvCfg(BpxVOPNavV2EnvCfg):
    """Stage 3 VOP-Nav V4: torso-reprojected 0-deg LiDAR + 10-deg depth camera + V2 rewards."""

    scene = BpxLidar0Cam10SceneCfg(num_envs=4096, env_spacing=12.0, replicate_physics=False)
    observations = BpxVOPTorsoObservationsCfg()


@configclass
class BpxVOPPlayV4EnvCfg(BpxVOPNavV4EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.curriculum.navigation.level = 5
        self.observations.policy.enable_corruption = False
