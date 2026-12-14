"""BPX USD articulation, joint order, and actuator limits for direct joint control."""

import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets import ArticulationCfg


JOINT_NAMES = tuple(
    f"{leg}_{joint}_joint"
    for leg in ("fl", "fr", "hl", "hr")
    for joint in ("hip_roll", "hip_pitch", "knee")
)


BPX_ROOT = Path(os.environ.get("BPX_ASSET_ROOT", Path(__file__).resolve().parents[3] / "BPX"))
BPX_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(BPX_ROOT / "usd/bpx.usd"),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False, linear_damping=0.0, angular_damping=0.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=4,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.42),
        joint_pos={
            "[fh]l_hip_roll_joint": -0.1,
            "[fh]r_hip_roll_joint": 0.1,
            ".*_hip_pitch_joint": 0.8,
            ".*_knee_joint": -1.4,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={
        "legs": DelayedPDActuatorCfg(
            joint_names_expr=[".*_hip_roll_joint", ".*_hip_pitch_joint", ".*_knee_joint"],
            stiffness=30.0, damping=1.0,
            effort_limit={".*_hip_roll_joint": 21.0, ".*_hip_pitch_joint": 21.0, ".*_knee_joint": 30.0},
            effort_limit_sim=30.0,
            velocity_limit_sim=20.0,
            min_delay=0, max_delay=0,
        ),
    },
    soft_joint_pos_limit_factor=0.95,
)
