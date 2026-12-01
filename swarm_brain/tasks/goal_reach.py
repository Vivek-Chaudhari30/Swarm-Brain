"""goal_reach: every drone gets its own random goal. Reward and termination: ``GoalTask``."""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import Tensor

from swarm_brain.sim.core import SwarmSim
from swarm_brain.sim.world import make_grid, sample_grid_positions
from swarm_brain.tasks.base import GoalTask


class GoalReachTask(GoalTask):
    """Random distinct spawn and goal positions per drone.

    Spawns and goals are drawn from a jittered grid (``spawn.spacing``) inside the arena shrunk by
    ``spawn.margin`` and limited to ``spawn.height_range``, so spawn points are pairwise at least
    ``spawn_min_separation`` apart and goals are distinct.
    """

    def __init__(self, cfg: DictConfig, sim: SwarmSim) -> None:
        super().__init__(cfg, sim)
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

    def sample_episode(self, sim: SwarmSim, counts: Tensor) -> tuple[Tensor, Tensor]:
        """Independent grid samples for spawns and goals, ``[E, N, 3]`` each."""
        return self._sample(sim), self._sample(sim)
