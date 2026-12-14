"""Passive playback markers; episode sampling is inherited from the upstream environment."""

import torch
import isaaclab.sim as sim_utils
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.utils.warp import raycast_mesh

from .environment import EvaluationEnv


class PlayEnv(EvaluationEnv):
    def __init__(self, cfg, **kwargs):
        self._markers = None
        self._marker_positions = torch.zeros(2 * cfg.scene.num_envs, 3, device=cfg.sim.device)
        self._hud = None
        super().__init__(cfg, **kwargs)
        self._markers = VisualizationMarkers(VisualizationMarkersCfg(
            prim_path='/Visuals/NavigationPlayback',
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
        self._markers.set_visibility(False)

    def _ground_points(self, xy, env_id):
        starts = self.scene.env_origins[env_id].expand(len(xy), -1).clone()
        starts[:, :2] += xy
        starts[:, 2] += 5.0
        directions = torch.zeros_like(starts)
        directions[:, 2] = -1.0
        points = raycast_mesh(starts, directions, self.scene['lidar'].meshes['/World/ground'])[0]
        if not torch.isfinite(points).all():
            raise RuntimeError('No terrain below a playback start/goal position')
        return points

    def _after_episode_reset(self, env_ids):
        for i in env_ids.tolist():
            ids = torch.tensor([i], device=self.device, dtype=torch.long)
            robot = self.scene['robot']
            goal = self.command_manager.get_term('goal')
            origin = self.scene.env_origins[i]
            pair = torch.stack((robot.data.root_pos_w[i, :2], goal.target_pos_w[i, :2])) - origin[:2]
            ground = self._ground_points(pair, i)
            self._marker_positions[2*i:2*i+2] = ground
            self._marker_positions[2*i:2*i+2, 2] += 0.09
            if self.record_episodes:
                start, target = pair.tolist()
                print(f'[PLAY] env={i} episode={self.episode_indices[i]+1} '
                      f'spawn=({start[0]:.2f}, {start[1]:.2f}) '
                      f'goal=({target[0]:.2f}, {target[1]:.2f})', flush=True)
        if self._markers is not None:
            self._markers.set_visibility(True)
            self._markers.visualize(self._marker_positions, marker_indices=[0, 1] * self.num_envs)

    def create_play_hud(self):
        import omni.ui as ui
        self._hud_window = ui.Window('Navigation Playback', width=340, height=150)
        self._hud_window.position_x = 25
        self._hud_window.position_y = 100
        with self._hud_window.frame:
            with ui.VStack(spacing=3):
                ui.Label('BLUE: spawn (fixed for this episode)', style={'color': 0xffffb040})
                ui.Label('GREEN: goal / arrival radius 0.5 m', style={'color': 0xff60ff60})
                self._hud = ui.Label('Starting...')

    def update_play_hud(self):
        if self._hud is None or self.initial_states[0] is None:
            return
        initial = self.initial_states[0]
        start, goal = initial['robot'], initial['goal']
        distance = float(self.command_manager.get_command('goal')[0, :2].norm())
        remaining = max(0., float(self.command_manager.get_term('goal').remaining_time[0]))
        self._hud.text = (f'Episode {self.episode_indices[0]} | distance {distance:.2f} m | {remaining:.1f} s left\n'
                          f'Spawn ({start[0]:.2f}, {start[1]:.2f})\n'
                          f'Goal    ({goal[0]:.2f}, {goal[1]:.2f})')
