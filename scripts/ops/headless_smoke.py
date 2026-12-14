#!/usr/bin/env python3
"""Verify BPX direct joint control and upstream navigation configuration on GPU."""

import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher


app = AppLauncher({'headless': True}).app
env = None
status_file = Path(__file__).resolve().parents[2] / '.ops' / 'headless-smoke-status.txt'


def mark_status(value):
    status_file.write_text(value + '\n')


mark_status('app_started')
try:
    import torch
    mark_status('torch_imported')

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available in the project environment')

    import gymnasium as gym
    mark_status('gymnasium_imported')
    import envs  # noqa: F401
    mark_status('envs_imported')
    from envs.bpx.nav_env_cfg import BpxEnvCfg
    from envs.go2.nav_env_cfg import Go2EnvCfg
    from envs.bpx.agents.ppo_cfg import BpxAgentCfg
    from envs.go2.agents.ppo_cfg import AgentCfg
    from assets.robot.bpx import JOINT_NAMES
    from assets import mdp
    mark_status('bpx_cfg_imported')
    from envs.go2.nav_env import Go2NavigationEnv
    mark_status('navigation_env_imported')
    from loco_rl.env.wrapper import NavigationVecEnvWrapper
    mark_status('project_imports_done')

    cfg = BpxEnvCfg()
    upstream = Go2EnvCfg()
    assert BpxAgentCfg().to_dict() == AgentCfg().to_dict()
    for name in ('commands', 'curriculum'):
        assert getattr(cfg, name).to_dict() == getattr(upstream, name).to_dict(), name
    assert cfg.episode_length_s == upstream.episode_length_s == 9.0
    assert cfg.sim.dt == upstream.sim.dt == 0.005
    assert cfg.decimation == upstream.decimation == 4
    assert cfg.scene.num_envs == upstream.scene.num_envs == 4096
    assert cfg.observations.policy.actions.func is mdp.last_action
    assert cfg.rewards.action_rate.func is mdp.action_rate_l2
    assert set(cfg.rewards.to_dict()) == set(upstream.rewards.to_dict())
    for name in upstream.rewards.to_dict():
        actual, expected = getattr(cfg.rewards, name), getattr(upstream.rewards, name)
        assert actual.func is expected.func and actual.weight == expected.weight, name
    cfg.scene.num_envs = 2
    env = Go2NavigationEnv(cfg)
    mark_status('environment_created')
    wrapper = NavigationVecEnvWrapper(env)
    observations, _ = wrapper.reset()
    mark_status('environment_reset')
    if tuple(observations.shape) != (2, 254) or wrapper.num_actions != 12:
        raise AssertionError((observations.shape, wrapper.num_actions))

    robot = env.scene['robot']
    joint_ids, names = robot.find_joints(list(JOINT_NAMES), preserve_order=True)
    assert tuple(names) == JOINT_NAMES
    action = env.action_manager.get_term('joint_position')
    assert not hasattr(action, 'low_level_policy')
    values = torch.linspace(-0.4, 0.4, 12, device=env.device).expand(2, -1)
    action.process_actions(values)
    torch.testing.assert_close(action.processed_actions,
                               robot.data.default_joint_pos[:, joint_ids] + 0.25 * values)
    local_start = robot.data.root_pos_w[:, :2] - env.scene.env_origins[:, :2]
    goal = env.command_manager.get_term('goal')
    local_goal = goal.target_pos_w[:, :2] - env.scene.env_origins[:, :2]
    assert ((local_start[:, 0] >= -5) & (local_start[:, 0] <= -4.5)).all()
    assert ((local_goal[:, 0] >= 4.5) & (local_goal[:, 0] <= 5)).all()
    assert ((goal.episode_duration >= 7) & (goal.episode_duration <= 9)).all()

    observations, _, rewards, done, _ = wrapper.step(values)
    mark_status('environment_stepped')
    if tuple(observations.shape) != (2, 254) or not torch.isfinite(observations).all():
        raise AssertionError('headless BPX step returned invalid BasicNav observations')
    assert not done.any() and torch.isfinite(rewards).all()
    torch.testing.assert_close(observations[:, 34:46], values)
    assert env.scene['lidar'].num_rays == 40
    assert env.scene['ray_caster'].num_rays == 168
    torch.testing.assert_close(env.scene['lidar']._ray_directions_w[..., 2],
                               torch.zeros((2, 40), device=env.device), atol=2e-4, rtol=0)
    mark_status('passed')
    print(f'BPX_HEADLESS_SMOKE_PASS cuda={torch.cuda.get_device_name()} obs=254 actions=12 upstream_task=matched',
          file=sys.stderr, flush=True)
except BaseException as error:
    detail = f'failed:{type(error).__name__}:{error}'
    mark_status(detail)
    traceback.print_exc(file=sys.stderr)
    sys.stderr.flush()
    raise
finally:
    if env is not None:
        env.close()
    app.close()
