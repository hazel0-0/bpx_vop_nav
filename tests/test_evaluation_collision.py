"""Scene-specific collision regressions without starting Isaac Sim."""
import ast
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]


def load_function(path, name, namespace):
    node = next(n for n in ast.parse((ROOT / path).read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), namespace)
    return namespace[name]


class EvaluationCollisionTest(unittest.TestCase):
    def test_selected_scene_controls_collision_termination(self):
        layouts = runpy.run_path(str(ROOT / 'source/envs/go2/evaluation/layouts.py'))
        geometry = runpy.run_path(str(ROOT / 'source/assets/mdp/geometry.py'))
        namespace = dict(torch=torch, SCENARIOS=layouts['SCENARIOS'],
                         footprint_clearances=geometry['footprint_clearances'])
        scene_path = 'source/envs/go2/evaluation/scene.py'
        for name in ('clearance', 'obstacle_collision'):
            load_function(scene_path, name, namespace)
        training_namespace = dict(torch=torch, footprint_clearances=geometry['footprint_clearances'],
                                  obstacle_state=lambda env: env.obstacle_scene_state)
        for name in ('obstacle_clearance', 'obstacle_collision'):
            load_function('source/assets/mdp/terminations.py', name, training_namespace)

        class Scene(dict):
            pass

        for scenario, spec in layouts['SCENARIOS'].items():
            with self.subTest(scenario=scenario):
                terrain = SimpleNamespace(obstacle_specs=[], terrain_generator=SimpleNamespace(
                    sub_terrains={'flat': object()}))
                cfg = SimpleNamespace(scene=SimpleNamespace(terrain=terrain),
                    sim=SimpleNamespace(), observations=SimpleNamespace(policy=SimpleNamespace()),
                    curriculum=SimpleNamespace(), events=SimpleNamespace(reset_robot=SimpleNamespace()),
                    terminations=SimpleNamespace(obstacle_collision=SimpleNamespace(
                        func=training_namespace['obstacle_collision'])),
                    commands=SimpleNamespace(goal=SimpleNamespace()))
                config_namespace = dict(namespace, Go2EnvCfg=lambda: cfg, DoneTerm=SimpleNamespace,
                    outside=None, probe=None, reset_scene=None, obstacle_specs=layouts['obstacle_specs'],
                    SceneCfg=SimpleNamespace(__post_init__=lambda scene: None))
                make_config = load_function('source/envs/go2/evaluation/environment.py',
                                            'make_config', config_namespace)
                make_config(scenario, 1, 'cpu', 123, None)
                scene = Scene(robot=SimpleNamespace(data=SimpleNamespace(
                    root_pos_w=torch.tensor([[100., 23., 0.]]))))
                scene.env_origins = torch.tensor([[100., 20., 0.]])
                obstacles = SimpleNamespace(scenario=scenario, positions=torch.tensor([[[0., 0.]]]),
                    radii=torch.tensor([.25]), half_sizes=torch.zeros(1, 2),
                    active=torch.tensor([[False]]))
                env = SimpleNamespace(cfg=cfg, scene=scene, obstacle_scene_state=obstacles)
                collision = cfg.terminations.obstacle_collision.func
                # y=3 is safe in all four scenes, beyond Training's old y=2.5 wall.
                self.assertFalse(collision(env).item())
                obstacles.active[:] = True
                obstacles.positions[:] = torch.tensor([0., 3.])
                self.assertTrue(collision(env).item())
                obstacles.active[:] = False
                scene['robot'].data.root_pos_w[:, 1] = 20. + spec['width'] / 2 - .2
                self.assertEqual(collision(env).item(), spec['walls'])


if __name__ == '__main__':
    unittest.main()
