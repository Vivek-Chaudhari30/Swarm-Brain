"""goal_reach: every drone gets its own random goal.

M1 PLACEHOLDER. Reward = ``progress * (d_prev - d) + collision * any_collision`` per drone. The full M2
reward adds the reach bonus and the action-smoothness penalty (coefficients already in the config).
"""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import Tensor

from swarm_brain.sim.collision import CollisionFlags
from swarm_brain.sim.core import SwarmSim
from swarm_brain.sim.world import make_grid, sample_grid_positions
from swarm_brain.tasks.base import Task


class GoalReachTask(Task):
    """Random distinct spawn and goal positions per drone.

    Spawns and goals are drawn from a jittered grid (``spawn.spacing``) inside the arena shrunk by
    ``spawn.margin`` and limited to ``spawn.height_range``, so spawn points are pairwise at least
    ``spawn_min_separation`` apart and goals are distinct.

    Args:
        cfg: ``task`` config node. sim: the simulator (for bounds, device, sizes).
    """

    def __init__(self, cfg: DictConfig, sim: SwarmSim) -> None:
        self.cfg = cfg
        self.episode_length = int(cfg.episode_length)
        self.goal_radius = float(cfg.goal_radius)
        self.w_progress = float(cfg.reward.progress)
        self.w_collision = float(cfg.reward.collision)

        sp = cfg.spawn
        spacing = float(sp.spacing)
        self.jitter = 0.5 * max(spacing - float(cfg.spawn_min_separation), 0.0)
        bmin, bmax = sim.world.bounds_min, sim.world.bounds_max
        lo = torch.stack([bmin[0] + sp.margin, bmin[1] + sp.margin, bmin.new_tensor(sp.height_range[0])])
        hi = torch.stack([bmax[0] - sp.margin, bmax[1] - sp.margin, bmin.new_tensor(sp.height_range[1])])
        self.cells = make_grid(lo, hi, spacing)  # [G, 3]
        if self.cells.shape[0] < sim.num_drones:
            raise ValueError("spawn grid too small for num_drones; enlarge the arena or reduce spacing")
        self.clearance = sim.radius + self.jitter + 0.1

        E, N = sim.num_envs, sim.num_drones
        self.goals = torch.zeros(E, N, 3, device=sim.device)
        self.prev_dist = torch.zeros(E, N, device=sim.device)

    def _sample(self, sim: SwarmSim) -> Tensor:
        return sample_grid_positions(
            self.cells,
            sim.num_drones,
            sim.num_envs,
            sim.gen,
            jitter=self.jitter,
            obstacles=sim.world.obstacles,
            obstacle_mask=sim.world.obstacle_mask,
            clearance=self.clearance,
        )

    def spawn(self, sim: SwarmSim) -> Tensor:
        """``[E, N, 3]`` spawn positions."""
        return self._sample(sim)

    def reset(self, sim: SwarmSim, env_mask: Tensor) -> None:
        """New goals for masked worlds; re-baseline the progress distance."""
        self.goals = torch.where(env_mask[:, None, None], self._sample(sim), self.goals)
        dist = torch.linalg.vector_norm(self.goals - sim.pos, dim=-1)
        self.prev_dist = torch.where(env_mask[:, None], dist, self.prev_dist)

    def reward(
        self,
        sim: SwarmSim,
        actions: Tensor,
        prev_actions: Tensor,
        collisions: CollisionFlags,
        alive_before: Tensor,
    ) -> Tensor:
        """``[E, N]`` placeholder reward (progress + collision); zero for drones dead before the step."""
        dist = torch.linalg.vector_norm(self.goals - sim.pos, dim=-1)
        r = self.w_progress * (self.prev_dist - dist) + self.w_collision * collisions.any.float()
        self.prev_dist = dist
        return r * alive_before.float()
