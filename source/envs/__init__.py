import gymnasium as gym

for task, config in [
    ('Unitree-Go2-VOP-BasicNav', 'Go2EnvCfg'),
    ('Unitree-Go2-VOP-BasicNav-Play', 'Go2PlayEnvCfg'),
]:
    gym.register(id=task, entry_point='envs.go2.nav_env:Go2NavigationEnv', disable_env_checker=True,
                 kwargs={'env_cfg_entry_point': 'envs.go2.nav_env_cfg:' + config,
                         'train_cfg_entry_point': 'envs.go2.agents.ppo_cfg:AgentCfg'})

for task, config in [
    ('Unitree-Go2-VOP-Nav', 'VOPNavEnvCfg'),
    ('Unitree-Go2-VOP-Nav-Play', 'VOPNavPlayEnvCfg'),
]:
    gym.register(id=task, entry_point='envs.go2.vop_nav_env:VOPNavigationEnv', disable_env_checker=True,
                 kwargs={'env_cfg_entry_point': 'envs.go2.vop_nav_env_cfg:' + config,
                         'train_cfg_entry_point': 'envs.go2.agents.vop_nav_ppo_cfg:VOPAgentCfg'})

for task, config, is_vop, is_play in (
    ('BPX-VOP-BasicNav', 'BpxEnvCfg', False, False),
    ('BPX-VOP-BasicNav-Play', 'BpxPlayEnvCfg', False, True),
    ('BPX-VOP-BasicNav-Torso', 'BpxTorsoEnvCfg', False, False),
    ('BPX-VOP-BasicNav-Torso-Play', 'BpxTorsoPlayEnvCfg', False, True),
    ('BPX-VOP-BasicNav-Lidar0', 'BpxLidar0EnvCfg', False, False),
    ('BPX-VOP-BasicNav-Lidar0-Play', 'BpxLidar0PlayEnvCfg', False, True),
    ('BPX-VOP-BasicNav-Cam10', 'BpxCam10EnvCfg', False, False),
    ('BPX-VOP-BasicNav-Cam10-Play', 'BpxCam10PlayEnvCfg', False, True),
    ('BPX-VOP-BasicNav-BpxRew', 'BpxBpxRewEnvCfg', False, False),
    ('BPX-VOP-BasicNav-BpxRew-Play', 'BpxBpxRewPlayEnvCfg', False, True),
    ('BPX-VOP-BasicNav-Cam10BpxRew', 'BpxCam10BpxRewEnvCfg', False, False),
    ('BPX-VOP-BasicNav-Cam10BpxRew-Play', 'BpxCam10BpxRewPlayEnvCfg', False, True),
    ('BPX-VOP-BasicNav-Agil25', 'BpxAgil25EnvCfg', False, False),
    ('BPX-VOP-BasicNav-Agil25-Play', 'BpxAgil25PlayEnvCfg', False, True),
    ('BPX-VOP-BasicNav-TorsoCam10', 'BpxTorsoCam10EnvCfg', False, False),
    ('BPX-VOP-BasicNav-TorsoCam10-Play', 'BpxTorsoCam10PlayEnvCfg', False, True),
    ('BPX-VOP-BasicNav-TorsoLidar0Cam10', 'BpxTorsoLidar0Cam10EnvCfg', False, False),
    ('BPX-VOP-BasicNav-TorsoLidar0Cam10-Play', 'BpxTorsoLidar0Cam10PlayEnvCfg', False, True),
    ('BPX-VOP-BasicNav-TorsoLidar0Cam10Agil25', 'BpxTorsoLidar0Cam10Agil25EnvCfg', False, False),
    ('BPX-VOP-BasicNav-TorsoLidar0Cam10Agil25-Play', 'BpxTorsoLidar0Cam10Agil25PlayEnvCfg', False, True),
    ('BPX-VOP-Nav', 'BpxVOPNavEnvCfg', True, False),
    ('BPX-VOP-Nav-Play', 'BpxVOPPlayEnvCfg', True, True),
    ('BPX-VOP-Nav-V2', 'BpxVOPNavV2EnvCfg', True, False),
    ('BPX-VOP-Nav-V2-Play', 'BpxVOPPlayV2EnvCfg', True, True),
    ('BPX-VOP-Nav-V3', 'BpxVOPNavV3EnvCfg', True, False),
    ('BPX-VOP-Nav-V3-Play', 'BpxVOPPlayV3EnvCfg', True, True),
    ('BPX-VOP-Nav-V4', 'BpxVOPNavV4EnvCfg', True, False),
    ('BPX-VOP-Nav-V4-Play', 'BpxVOPPlayV4EnvCfg', True, True),
):
    env_module = 'envs.go2.vop_nav_env' if is_vop else 'envs.go2.nav_env'
    train_module = 'envs.bpx.agents.vop_nav_ppo_cfg' if is_vop else 'envs.bpx.agents.ppo_cfg'
    train_config = 'BpxVOPAgentCfg' if is_vop else 'BpxAgentCfg'
    gym.register(id=task, entry_point=env_module + (':VOPNavigationEnv' if is_vop else ':Go2NavigationEnv'),
                 disable_env_checker=True,
                 kwargs={'env_cfg_entry_point': 'envs.bpx.' + ('vop_nav_env_cfg:' if is_vop else 'nav_env_cfg:') + config,
                         'train_cfg_entry_point': train_module + ':' + train_config})
