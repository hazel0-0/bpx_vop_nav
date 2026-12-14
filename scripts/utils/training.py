"""Passive navigation visualization; task sampling and rewards remain upstream."""
import json
from pathlib import Path
import types

import torch
import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg



class NavigationVisualization:
    def __init__(self, env, run, enabled):
        self.env = env
        self.run = Path(run)
        self.enabled = enabled
        self.episode = 0
        self.steps = 0
        self.last_start = None
        self.last_goal = None
        self.hud = None
        self.window = None
        self.markers = None
        if enabled:
            self.markers = VisualizationMarkers(VisualizationMarkersCfg(
                prim_path='/Visuals/NavigationTraining',
                markers={
                    'spawn_blue': sim_utils.CylinderCfg(
                        radius=0.4, height=0.04,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.02, 0.25, 1.0), emissive_color=(0.01, 0.08, 0.35))),
                    'goal_green': sim_utils.CylinderCfg(
                        radius=0.5, height=0.04,
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.05, 1.0, 0.12), emissive_color=(0.02, 0.35, 0.04))),
                },
            ))
            self.markers.set_visibility(False)

    def create_hud(self):
        if not self.enabled:
            return
        import omni.ui as ui
        self.window = ui.Window('Navigation Training', width=350, height=170)
        self.window.position_x = 25
        self.window.position_y = 100
        with self.window.frame:
            with ui.VStack(spacing=3):
                ui.Label('BLUE: spawn | GREEN: goal (0.5 m radius)', style={'color': 0xff70ff70})
                self.hud = ui.Label('Starting training...')

    def reset(self, ids, old_lengths, starts, goals):
        env = self.env
        selected = (ids == 0).nonzero().flatten()
        if len(selected) and old_lengths[selected[0]] > 0:
            i = 0
            result = {name: float(values[i]) for name, values in env.episode_results.items()}
            row = dict(episode=self.episode, initial_state=dict(robot=self.last_start, goal=self.last_goal),
                       success=int(result['success']), collision=int(result['collision']),
                       fall=int(result['fall']), outside=int(result['outside']),
                       timeout=int(result['timeout']), distance=result['distance'], duration=result['duration'],
                       terrain_level=int(env.scene.terrain.terrain_levels[i]))
            with (self.run / 'episodes.jsonl').open('a') as stream:
                stream.write(json.dumps(row) + '\n')
            self.episode += 1

        if 0 not in ids.tolist():
            return
        robot = env.scene['robot']
        command = env.command_manager.get_term('goal')
        origin = env.scene.env_origins[0]
        index = int(selected[0])
        start_local = [float(value) for value in starts[index].tolist()]
        goal_local = [float(value) for value in goals[index].tolist()]
        self.last_start = [*start_local, float(robot.data.default_root_state[0, 2])]
        self.last_goal = [*goal_local, 0.0]
        if self.enabled:
            spawn_position = origin.clone()
            goal_position = origin.clone()
            spawn_position[:2] += starts[index]
            goal_position[:2] += goals[index]
            spawn_position[2] += robot.data.default_root_state[0, 2]
            positions = torch.stack((spawn_position, goal_position))
            positions[:, 2] += 0.08
            self.markers.set_visibility(True)
            self.markers.visualize(positions, marker_indices=[0, 1])
            print(f'[TRAIN VIS] episode={self.episode + 1} '
                  f'spawn=({self.last_start[0]:.2f}, {self.last_start[1]:.2f}) '
                  f'goal=({self.last_goal[0]:.2f}, {self.last_goal[1]:.2f}) '
                  f'level={int(env.scene.terrain.terrain_levels[0])}', flush=True)
        self.update_hud()

    def update_hud(self):
        if not self.enabled or self.hud is None or self.last_start is None:
            return
        command = self.env.command_manager.get_command('goal')[0, :2]
        distance = float(command.norm())
        remaining = float(self.env.command_manager.get_term('goal').remaining_time[0])
        level = int(self.env.scene.terrain.terrain_levels[0])
        self.hud.text = (f'Episode {self.episode + 1} | level {level} | distance {distance:.2f} m\n'
                         f'{max(0., remaining):.1f} s left\n'
                         f'Spawn ({self.last_start[0]:.2f}, {self.last_start[1]:.2f})\n'
                         f'Goal   ({self.last_goal[0]:.2f}, {self.last_goal[1]:.2f})')


def install_navigation_visualization(env, run):
    """Observe resets and steps without changing task state or consuming RNG."""
    env._navigation_visualization = NavigationVisualization(env, run, enabled=True)
    original_reset = env._reset_idx

    @torch.inference_mode()
    def reset_idx(self, env_ids):
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        old_lengths = self.episode_length_buf[ids].clone()
        original_reset(ids)
        origin = self.scene.env_origins[ids, :2]
        starts = self.scene['robot'].data.root_pos_w[ids, :2] - origin
        goals = self.command_manager.get_term('goal').target_pos_w[ids, :2] - origin
        self._navigation_visualization.reset(ids, old_lengths, starts, goals)

    env._reset_idx = types.MethodType(reset_idx, env)
    original_step = env.step

    @torch.inference_mode()
    def step(self, actions):
        result = original_step(actions)
        self._navigation_visualization.steps += 1
        if self._navigation_visualization.steps % 10 == 0:
            self._navigation_visualization.update_hud()
        return result

    env.step = types.MethodType(step, env)
