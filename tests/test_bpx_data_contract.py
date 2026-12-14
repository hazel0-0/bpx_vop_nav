import numpy as np
import pytest

from stage2.collect.data import check_block


def make_block(action_dim, *, bpx=True):
    steps, envs = 2, 2
    dtype = np.float32
    block = {
        'global_step': np.arange(steps, dtype=np.int64),
        'episode_id': np.zeros((steps, envs), dtype=np.int64),
        'episode_step': np.broadcast_to(np.arange(steps)[:, None], (steps, envs)).copy(),
        'history_valid': np.broadcast_to((np.arange(steps) >= 4)[:, None], (steps, envs)).copy(),
        'lidar_ranges': np.ones((steps, envs, 40), dtype=dtype),
        'lidar_hit_valid': np.ones((steps, envs, 40), dtype=bool),
        'lidar_origin_w': np.zeros((steps, envs, 3), dtype=dtype),
        'policy_lidar_ranges': np.ones((steps, envs, 40), dtype=dtype),
        'robot_root_state_w': np.zeros((steps, envs, 13), dtype=dtype),
        'joint_positions': np.zeros((steps, envs, 12), dtype=dtype),
        'joint_velocities': np.zeros((steps, envs, 12), dtype=dtype),
        'goal_position_w': np.zeros((steps, envs, 3), dtype=dtype),
        'obstacle_positions_env': np.zeros((steps, envs, 22, 2), dtype=dtype),
        'obstacle_velocities_w': np.zeros((steps, envs, 22, 2), dtype=dtype),
        'obstacle_active': np.zeros((steps, envs, 22), dtype=bool),
        'done_after_step': np.zeros((steps, envs), dtype=bool),
        'truncated_after_step': np.zeros((steps, envs), dtype=bool),
        'terminated_after_step': np.zeros((steps, envs), dtype=bool),
        'reward': np.zeros((steps, envs), dtype=dtype),
        'terminal_success': np.zeros((steps, envs), dtype=bool),
        'terminal_collision': np.zeros((steps, envs), dtype=bool),
        'terminal_fall': np.zeros((steps, envs), dtype=bool),
        'terminal_outside': np.zeros((steps, envs), dtype=bool),
        'env_origins_w': np.zeros((envs, 3), dtype=dtype),
        'curriculum_level': np.zeros(envs, dtype=np.int32),
        'wall_root_state_w': np.zeros((envs, 2, 13), dtype=dtype),
    }
    block['robot_root_state_w'][..., 3] = 1.0
    angles = np.arange(40, dtype=dtype) * (2 * np.pi / 40) - np.pi
    ray = np.stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)), axis=-1)
    block['lidar_directions_w'] = np.broadcast_to(
        ray, (steps, envs, 40, 3)).copy().astype(dtype)
    actions = np.zeros((steps, envs, action_dim), dtype=dtype)
    block['actions'] = actions
    if action_dim == 3:
        body = np.broadcast_to(np.asarray([0.25, 0.1, 0.5], dtype=dtype),
                               (steps, envs, 3)).copy()
        block.update(
            action_schema_version=np.full(steps, 2, dtype=np.int16),
            cmd_body=body,
            cmd_loco_obs=body * np.asarray([2.0, 2.0, 0.25], dtype=dtype),
            measured_heading_velocity=np.zeros((steps, envs, 3), dtype=dtype),
            low_level_joint_actions=np.zeros((steps, envs, 12), dtype=dtype),
            lidar_parent_quat_w=np.broadcast_to(
                np.asarray([1.0, 0.0, 0.0, 0.0], dtype=dtype), (steps, envs, 4)).copy(),
        )
    return block


def test_bpx_velocity_collection_contract_accepts_valid_block():
    check_block(make_block(3), num_envs=2, steps=2)


def test_legacy_go2_joint_action_block_remains_readable():
    check_block(make_block(12, bpx=False), num_envs=2, steps=2)


def test_bpx_collection_rejects_wrong_locomotion_command_scale():
    block = make_block(3)
    block['cmd_loco_obs'][0, 0, 0] = 99.0
    with pytest.raises(AssertionError, match='cmd_loco_obs'):
        check_block(block, num_envs=2, steps=2)


def test_bpx_collection_rejects_commands_outside_physical_limits():
    block = make_block(3)
    block['cmd_body'][0, 0, 1] = 0.6
    block['cmd_loco_obs'][0, 0, 1] = 1.2
    with pytest.raises(AssertionError, match='cmd_body exceeds'):
        check_block(block, num_envs=2, steps=2)


def test_collection_rejects_action_arrays_without_an_explicit_action_axis():
    block = make_block(3)
    block['actions'] = block['actions'][..., 0]
    with pytest.raises(AssertionError, match='explicit final action dimension'):
        check_block(block, num_envs=2, steps=2)
