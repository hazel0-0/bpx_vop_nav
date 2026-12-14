"""Regression checks for upstream joint policies and passive monitoring."""
import ast
from pathlib import Path
from types import SimpleNamespace
import types

import pytest

torch = pytest.importorskip('torch')
ROOT = Path(__file__).resolve().parents[1]


def source_function(relative_path, name, namespace):
    node = next(item for item in ast.parse((ROOT / relative_path).read_text()).body
                if isinstance(item, ast.FunctionDef) and item.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), relative_path, 'exec'), namespace)
    return namespace[name]


@pytest.mark.parametrize('kind,obs_dim', [('BasicNavActorCritic', 254), ('VOPNavActorCritic', 977)])
def test_joint_policy_outputs_and_optimizes_twelve_actions(kind, obs_dim):
    from loco_rl import modules
    model = getattr(modules, kind)(obs_dim, obs_dim, 12)
    observations = torch.randn(3, obs_dim)
    actions = model.act(observations)
    assert actions.shape == (3, 12)
    assert model.evaluate(observations).shape == (3, 1)
    loss = -model.get_actions_log_prob(actions).mean() + model.evaluate(observations).square().mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    restored = getattr(modules, kind)(obs_dim, obs_dim, 12)
    restored.load_state_dict(model.state_dict())
    torch.testing.assert_close(restored.act_inference(observations), model.act_inference(observations))
    with pytest.raises(ValueError):
        getattr(modules, kind)(obs_dim, obs_dim, 3)


def test_navigation_curriculum_matches_original_distance_thresholds():
    curriculum = source_function('source/assets/mdp/curriculum.py', 'navigation_curriculum', {'torch': torch})
    terrain = SimpleNamespace(terrain_levels=torch.tensor([3, 3, 3]), terrain_types=torch.zeros(3, dtype=torch.long),
                              terrain_origins=torch.arange(30).reshape(10, 1, 3), env_origins=torch.zeros(3, 3, dtype=torch.long))
    env = SimpleNamespace(device='cpu', episode_length_buf=torch.ones(3), scene=SimpleNamespace(terrain=terrain),
                          command_manager=SimpleNamespace(get_command=lambda _: torch.tensor([[0.4, 0, 0], [2.1, 0, 0], [1., 0, 0]])))
    curriculum(env, torch.arange(3))
    assert terrain.terrain_levels.tolist() == [4, 2, 3]
    env.freeze_curriculum = True
    curriculum(env, torch.arange(3))
    assert terrain.terrain_levels.tolist() == [4, 2, 3]


def test_monitoring_does_not_change_resets_steps_or_rng():
    class Monitor:
        def __init__(self, *args, **kwargs):
            self.steps = 0
            self.reset_count = 0
        def reset(self, ids, old_lengths, starts, goals):
            self.reset_count += 1
            assert starts.shape == goals.shape == (len(ids), 2)
        def update_hud(self):
            pass

    install = source_function('scripts/utils/training.py', 'install_navigation_visualization',
                              {'torch': torch, 'types': types, 'NavigationVisualization': Monitor})
    class Env:
        def __init__(self):
            self.device = 'cpu'
            self.episode_length_buf = torch.ones(2)
            self.origins = torch.zeros(2, 3)
            self.positions = torch.zeros(2, 3)
            self.goals = torch.zeros(2, 3)
            self.command_manager = SimpleNamespace(get_term=lambda _: SimpleNamespace(target_pos_w=self.goals))
            class Scene(dict):
                pass
            self.scene = Scene(robot=SimpleNamespace(data=SimpleNamespace(root_pos_w=self.positions)))
            self.scene.env_origins = self.origins
        def _reset_idx(self, ids):
            self.positions[ids] = torch.rand(len(ids), 3)
            self.goals[ids] = torch.rand(len(ids), 3)
            self.episode_length_buf[ids] = 0
        def step(self, actions):
            self.positions += actions
            return self.positions.clone()
    plain, observed = Env(), Env()
    install(observed, 'unused')
    for ids in (torch.tensor([1, 0]), torch.tensor([1])):
        torch.manual_seed(42)
        plain._reset_idx(ids)
        expected_rng = torch.random.get_rng_state()
        torch.manual_seed(42)
        observed._reset_idx(ids)
        assert torch.equal(torch.random.get_rng_state(), expected_rng)
        torch.testing.assert_close(plain.positions, observed.positions)
        torch.testing.assert_close(plain.goals, observed.goals)
    actions = torch.ones(2, 3)
    torch.testing.assert_close(plain.step(actions), observed.step(actions))
