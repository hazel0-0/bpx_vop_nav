import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from ..config import input_config, label_config
from ..progress import print_progress


def check_block(data, num_envs, steps, previous=None):
    shapes = {
        'global_step': (steps,), 'episode_id': (steps, num_envs),
        'episode_step': (steps, num_envs), 'history_valid': (steps, num_envs),
        'lidar_ranges': (steps, num_envs, 40), 'lidar_hit_valid': (steps, num_envs, 40),
        'lidar_origin_w': (steps, num_envs, 3),
        'lidar_directions_w': (steps, num_envs, 40, 3),
        'policy_lidar_ranges': (steps, num_envs, 40),
        'robot_root_state_w': (steps, num_envs, 13),
        'joint_positions': (steps, num_envs, 12), 'joint_velocities': (steps, num_envs, 12),
        'goal_position_w': (steps, num_envs, 3),
        'obstacle_positions_env': (steps, num_envs, 22, 2),
        'obstacle_velocities_w': (steps, num_envs, 22, 2),
        'obstacle_active': (steps, num_envs, 22),
        'done_after_step': (steps, num_envs), 'truncated_after_step': (steps, num_envs),
        'terminated_after_step': (steps, num_envs), 'reward': (steps, num_envs),
        'terminal_success': (steps, num_envs), 'terminal_collision': (steps, num_envs),
        'terminal_fall': (steps, num_envs), 'terminal_outside': (steps, num_envs),
        'env_origins_w': (num_envs, 3), 'curriculum_level': (num_envs,),
        'wall_root_state_w': (num_envs, 2, 13),
    }
    for name, shape in shapes.items():
        assert name in data, f'missing {name}'
        value = data[name]
        assert value.shape == shape, (name, value.shape, shape)
        if value.dtype.kind == 'f':
            assert np.isfinite(value).all(), f'nonfinite {name}'
    assert 'actions' in data and data['actions'].ndim == 3, 'actions must have an explicit final action dimension'
    assert data['actions'].shape[:2] == (steps, num_envs)
    assert data['actions'].shape[-1] in (3, 12), data['actions'].shape
    assert np.isfinite(data['actions']).all(), 'nonfinite actions'
    if data['actions'].shape[-1] == 3:
        bpx_shapes = {
            'action_schema_version': (steps,),
            'cmd_body': (steps, num_envs, 3),
            'cmd_loco_obs': (steps, num_envs, 3),
            'measured_heading_velocity': (steps, num_envs, 3),
            'low_level_joint_actions': (steps, num_envs, 12),
            'lidar_parent_quat_w': (steps, num_envs, 4),
        }
        for name, shape in bpx_shapes.items():
            assert name in data and data[name].shape == shape, name
            assert np.isfinite(data[name]).all(), name
        assert np.all(data['action_schema_version'] == 2)
        np.testing.assert_allclose(
            data['cmd_loco_obs'], data['cmd_body'] * np.asarray([2.0, 2.0, 0.25]),
            atol=1e-6, rtol=0, err_msg='cmd_loco_obs does not match scaled cmd_body'
        )
        limits = np.asarray([1.5, 0.5, 2.0])
        assert (np.abs(data['cmd_body']) <= limits + 1e-6).all(), 'cmd_body exceeds BPX physical limits'
    for name in ('lidar_ranges', 'policy_lidar_ranges'):
        assert ((data[name] >= 0.12 - 1e-6) & (data[name] <= 6.0 + 1e-6)).all(), name
    assert np.array_equal(data['done_after_step'],
                          data['terminated_after_step'] | data['truncated_after_step'])
    assert np.array_equal(data['history_valid'], data['episode_step'] >= 4)
    # Validate the recorded scan itself, without assuming native yaw-mode rotation.
    q = data['robot_root_state_w'][..., 3:7]
    np.testing.assert_allclose(np.linalg.norm(q, axis=-1), 1.0, atol=1e-4)
    directions = data['lidar_directions_w']
    np.testing.assert_allclose(np.linalg.norm(directions, axis=-1), 1.0, atol=2e-5, rtol=0)
    if data['actions'].shape[-1] == 12:
        np.testing.assert_allclose(directions[..., 2], 0.0, atol=2e-5, rtol=0)
    else:
        parent_q = data['lidar_parent_quat_w']
        np.testing.assert_allclose(np.linalg.norm(parent_q, axis=-1), 1.0, atol=1e-4)
        np.testing.assert_allclose(directions[..., 2], 0.0, atol=2e-4, rtol=0)

    w, x, y, z = np.moveaxis(q, -1, 0)
    heading = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = np.cos(heading)[..., None], np.sin(heading)[..., None]
    heading_x = c * directions[..., 0] + s * directions[..., 1]
    heading_y = -s * directions[..., 0] + c * directions[..., 1]
    angles = np.unwrap(np.arctan2(heading_y, heading_x), axis=-1)
    spacing = np.diff(np.concatenate((angles, angles[..., :1] + 2 * np.pi), axis=-1), axis=-1)
    assert (spacing > 0.0).all(), 'LiDAR ray bearings must remain ordered after heading projection'
    np.testing.assert_allclose(spacing.sum(-1), 2 * np.pi, atol=2e-5, rtol=0)
    if data['actions'].shape[-1] == 12:
        np.testing.assert_allclose(spacing, 2 * np.pi / 40, atol=2e-5, rtol=0)
    if previous is None:
        assert np.all(data['episode_id'][0] == 0)
        assert np.all(data['episode_step'][0] == 0)
        assert data['global_step'][0] == 0
    else:
        _check_transition(previous, {k: data[k][0] for k in
                          ('global_step', 'episode_id', 'episode_step')})
    assert np.all(np.diff(data['global_step']) == 1)
    for i in range(1, steps):
        _check_transition({k: data[k][i - 1] for k in
                           ('global_step', 'episode_id', 'episode_step', 'done_after_step')},
                          {k: data[k][i] for k in ('global_step', 'episode_id', 'episode_step')})
    return {k: data[k][-1].copy() for k in
            ('global_step', 'episode_id', 'episode_step', 'done_after_step')}


def _check_transition(old, new):
    done = old['done_after_step']
    assert new['global_step'] == old['global_step'] + 1
    assert np.array_equal(new['episode_id'], old['episode_id'] + done)
    expected_step = np.where(done, 0, old['episode_step'] + 1)
    assert np.array_equal(new['episode_step'], expected_step), 'episode boundary/step mismatch'


def validate_dataset(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    n, steps = manifest['num_envs'], manifest['steps_per_file']
    assert len(manifest['files']) == manifest['requested_files']
    assert len(list(directory.glob('raw_*.npz'))) == manifest['requested_files']
    previous, valid, done_count, total_bytes = None, 0, 0, 0
    levels = {}
    for record in manifest['files']:
        path = directory / record['name']
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == record['sha256'], f'checksum mismatch: {path}'
        with np.load(path, allow_pickle=False) as data:
            previous = check_block(data, n, steps, previous)
            valid += int(data['history_valid'].sum())
            done_count += int(data['done_after_step'].sum())
            for level in np.unique(data['curriculum_level']):
                mask = data['curriculum_level'] == level
                key = str(int(level))
                row = levels.setdefault(key, {'records': 0, 'completed_episodes': 0,
                                               'successes': 0, 'collisions': 0, 'falls': 0})
                row['records'] += int(mask.sum()) * steps
                row['completed_episodes'] += int(data['done_after_step'][:, mask].sum())
                for field, key2 in [('terminal_success', 'successes'),
                                    ('terminal_collision', 'collisions'), ('terminal_fall', 'falls')]:
                    row[key2] += int(data[field][:, mask].sum())
        total_bytes += path.stat().st_size
    return dict(passed=True, files=len(manifest['files']), num_envs=n, steps_per_file=steps,
                environment_steps=len(manifest['files']) * n * steps,
                history_valid_samples=valid, completed_episodes=done_count, bytes=total_bytes,
                levels=levels, labels_present=False,
                checks=['all_files_read', 'sha256', 'shapes', 'finite_values', 'range_bounds',
                        'unit_rays', 'ray_angular_spacing',
                        'within_and_across_file_episode_continuity'])


def split_environments(levels, fraction, seed):
    """Stratify by level and keep each environment entirely in one split."""
    if not 0 < fraction < 1 or len(levels) < 2:
        raise ValueError('need at least two environments and 0 < val_fraction < 1')
    rng = np.random.default_rng(seed)
    validation = []
    for level in np.unique(levels):
        ids = rng.permutation(np.flatnonzero(levels == level))
        if len(ids) >= 2:
            validation.extend(ids[:max(1, min(len(ids) - 1, round(len(ids) * fraction)))].tolist())
        elif rng.random() < fraction:
            validation.extend(ids.tolist())
    if not validation:
        validation = [int(rng.integers(len(levels)))]
    if len(validation) == len(levels):
        validation.pop()
    validation = sorted(validation)
    return {'train': sorted(set(range(len(levels))) - set(validation)), 'val': validation}


def prepare_dataset(source, output, *, horizon=1., maximum=4.5, val_fraction=.1,
                    seed=123, shard_size=8192, label_batch_size=64, device='cpu', max_samples_per_split=None,
                    history_stride=1, scan_mode='sensor_heading',
                    check_stop=None, on_progress=None):
    """Publish manifest.json only after all selected raw data has been prepared."""
    import torch
    from ..geometry import heading_lidar, make_labels
    from ..scan import torso_reproject_scan

    source, output = Path(source).resolve(), Path(output).resolve()
    if check_stop is None:
        check_stop = lambda: None
    check_stop()
    if history_stride < 1:
        raise ValueError('history_stride must be >= 1')
    if scan_mode not in ('sensor_heading', 'torso_ego_compensated'):
        raise ValueError(f'unsupported scan_mode: {scan_mode}')
    if not (math.isfinite(horizon) and math.isfinite(maximum) and horizon > 0 and maximum > 0):
        raise ValueError('positive finite horizon and maximum required')
    if min(shard_size, label_batch_size) <= 0 or seed < 0:
        raise ValueError('positive shard/batch sizes and nonnegative seed required')
    if max_samples_per_split is not None and max_samples_per_split <= 0:
        raise ValueError('max_samples_per_split must be positive')
    if source == output or source in output.parents:
        raise ValueError('prepared data must be outside the raw collection')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'output must be empty: {output}')
    raw_bytes = (source / 'manifest.json').read_bytes()
    raw = json.loads(raw_bytes)
    if len(raw['files']) != raw['requested_files'] or len(list(source.glob('raw_*.npz'))) != raw['requested_files']:
        raise ValueError('raw collection is incomplete; wait for collection to finish')
    acceptance = source / 'acceptance.json'
    if not acceptance.is_file() or not json.loads(acceptance.read_text()).get('passed'):
        raise ValueError('raw collection acceptance missing or failed; wait for successful collection validation')
    if raw.get('obstacle_orientation_wxyz') != [1., 0., 0., 0.]:
        raise ValueError('full-boundary labels require the recorded axis-aligned obstacles')
    output.mkdir(parents=True, exist_ok=True)
    package = Path(__file__).resolve().parents[1]
    info = dict(schema_version=1, source=str(source), source_manifest_sha256=hashlib.sha256(raw_bytes).hexdigest(),
                implementation_sha256={name: hashlib.sha256((package / name).read_bytes()).hexdigest()
                                       for name in ('collect/data.py', 'geometry.py', 'config.py', 'scan.py')},
                label_config=label_config(horizon, maximum, raw['robot_collision_proxy_radius_m']),
                input_config=input_config(raw['control_dt_s'], raw['lidar_range_m'],
                                          history_stride=history_stride, scan_mode=scan_mode),
                seed=seed, val_fraction=val_fraction, max_samples_per_split=max_samples_per_split,
                subset=max_samples_per_split is not None, splits={}, shards=[], raw_files_verified=[])
    counts = {'train': 0, 'val': 0}
    need_tail = 4 * history_stride
    previous, tail, tail_episode = None, None, None
    tail_raw = None
    origins = levels = walls = None
    started = time.monotonic()
    written_bytes = 0
    for record in raw['files']:
        file_started = time.monotonic()
        previous_samples = sum(counts.values())
        check_stop()
        path = (source / record['name']).resolve()
        if path.parent != source or path.suffix != '.npz':
            raise ValueError(f'invalid raw block path: {path}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError(f'checksum mismatch: {path}')
        with np.load(path, allow_pickle=False) as archive:
            block = {key: archive[key] for key in archive.files}
        previous = check_block(block, raw['num_envs'], raw['steps_per_file'], previous)
        if levels is None:
            origins, levels, walls = (block[k].copy() for k in ('env_origins_w', 'curriculum_level', 'wall_root_state_w'))
            info['splits'] = split_environments(levels, val_fraction, seed)
        elif not all(np.array_equal(a, b) for a, b in ((origins, block['env_origins_w']),
                      (levels, block['curriculum_level']), (walls, block['wall_root_state_w']))):
            raise ValueError('environment geometry/levels changed between files')
        tail_length = 0 if tail_episode is None else len(tail_episode)
        episodes = block['episode_id'] if tail_episode is None else np.concatenate((tail_episode, block['episode_id']))
        if scan_mode == 'sensor_heading':
            scans = heading_lidar(block)
            history = scans if tail is None else np.concatenate((tail, scans))
        else:
            raw_fields = ('lidar_ranges', 'lidar_hit_valid', 'lidar_origin_w', 'lidar_directions_w', 'robot_root_state_w')
            raw_cat = {
                k: (block[k] if tail_raw is None else np.concatenate((tail_raw[k], block[k])))
                for k in raw_fields
            }
        valid_mask = block['episode_step'] >= need_tail
        for split, ids in info['splits'].items():
            times, envs = np.nonzero(valid_mask & np.isin(np.arange(raw['num_envs']), ids)[None])
            if max_samples_per_split is not None:
                remaining = max(0, max_samples_per_split - counts[split])
                times, envs = times[:remaining], envs[:remaining]
            for start in range(0, len(times), shard_size):
                check_stop()
                t, e = times[start:start + shard_size], envs[start:start + shard_size]
                end = tail_length + t
                if (end < need_tail).any():
                    raise ValueError('valid sample has insufficient history')
                if not all(np.array_equal(episodes[end - (4 - k) * history_stride, e], block['episode_id'][t, e])
                           for k in range(5)):
                    raise ValueError('five-frame window crosses an episode boundary')
                if scan_mode == 'sensor_heading':
                    window = np.stack([history[end - (4 - k) * history_stride, e] for k in range(5)], 1)
                else:
                    target_robot = torch.as_tensor(raw_cat['robot_root_state_w'][end, e], dtype=torch.float32, device=device)
                    target_xy = target_robot[:, :2]
                    target_quat = target_robot[:, 3:7]
                    frames_reproj = []
                    with torch.no_grad():
                        for k in range(5):
                            idx = end - (4 - k) * history_stride
                            r_k = torch.as_tensor(raw_cat['lidar_ranges'][idx, e], dtype=torch.float32, device=device)
                            v_k = torch.as_tensor(raw_cat['lidar_hit_valid'][idx, e], dtype=torch.bool, device=device)
                            s_k = torch.as_tensor(raw_cat['lidar_origin_w'][idx, e, :2], dtype=torch.float32, device=device)
                            d_k = torch.as_tensor(raw_cat['lidar_directions_w'][idx, e, :, :2], dtype=torch.float32, device=device)
                            frames_reproj.append(
                                torso_reproject_scan(r_k, v_k, s_k, d_k, target_xy, target_quat).cpu().numpy()
                            )
                    window = np.stack(frames_reproj, axis=1).astype(np.float32)
                directory = output / f'shard_{len(info["shards"]):06d}'
                directory.mkdir()
                np.save(directory / 'history.npy', window, allow_pickle=False)
                identity = np.stack((e, block['episode_id'][t, e], block['global_step'][t]), -1)
                np.save(directory / 'sample_ids.npy', identity, allow_pickle=False)
                target = np.lib.format.open_memmap(directory / 'targets.npy', mode='w+', dtype=np.float32,
                                                   shape=(len(t), 360, 2))
                for offset in range(0, len(t), label_batch_size):
                    check_stop()
                    stop = offset + label_batch_size
                    target[offset:stop] = make_labels(block, raw, t[offset:stop], e[offset:stop],
                                                      horizon=horizon, maximum=maximum, device=device)
                target.flush()
                del target
                info['shards'].append(dict(path=directory.name, split=split, samples=len(t),
                    sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.glob('*.npy')}))
                counts[split] += len(t)
                written_bytes += sum(p.stat().st_size for p in directory.glob('*.npy'))
        tail_episode = episodes[-need_tail:].copy()
        if scan_mode == 'sensor_heading':
            tail = history[-need_tail:].copy()
        else:
            tail_raw = {k: v[-need_tail:].copy() for k, v in raw_cat.items()}
        info['raw_files_verified'].append(record)
        progress = dict(source_file=path.name, completed_files=len(info['raw_files_verified']),
                        requested_files=raw['requested_files'], samples=counts.copy())
        (output / 'progress.json').write_text(json.dumps(progress, indent=2))
        if on_progress is not None:
            on_progress(progress)
        now = time.monotonic()
        print_progress('Label generation', len(info['raw_files_verified']), raw['requested_files'], now - started, {
            'Source file': path.name,
            'Throughput': f'{(sum(counts.values()) - previous_samples) / (now - file_started):.0f} samples/s',
            'Train samples': counts['train'],
            'Val samples': counts['val'],
            'Completed shards': len(info['shards']),
            'File time': f'{now - file_started:.3f}s',
            'Written prepared data': f'{written_bytes / 2**30:.3f} GiB',
        })
        if max_samples_per_split is not None and all(n >= max_samples_per_split for n in counts.values()):
            break
    if not all(counts.values()):
        raise ValueError(f'both splits need valid five-frame samples: {counts}')
    info['samples'] = counts
    check_stop()
    temporary = output / 'manifest.json.tmp'
    temporary.write_text(json.dumps(info, indent=2))
    temporary.replace(output / 'manifest.json')
    print('PREPARATION COMPLETE: ' + json.dumps(counts), flush=True)
    return info
