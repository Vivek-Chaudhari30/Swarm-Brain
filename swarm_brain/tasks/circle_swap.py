"""circle_swap: N drones start evenly spaced on a horizontal circle and fly to the antipodal point.

The main collision-avoidance benchmark: every straight-line path crosses the centre at about the same time.
Reward and termination are shared with goal_reach (``GoalTask``).
"""

from __future__ import annotations

import math

import torch
from omegaconf import DictConfig
from torch import Tensor

from swarm_brain.sim.core import SwarmSim
from swarm_brain.tasks.base import GoalTask


class CircleSwapTask(GoalTask):
    """Per world: radius ``R ~ U(circle_radius_range)``, height ``h ~ U(height_range)``, random phase.

    Drone ``i`` starts at ``c + R (cos(phi + 2 pi i / N), sin(...), 0)`` at height ``h``, with ``c`` the arena
    centre, and its goal is ``2 c - start`` (antipodal, same height).

    Neighbouring spawn points are ``2 R sin(pi / N)`` apart. To keep that at least ``spawn_min_separation``
    for large N, the sampled radius is raised to ``R_min(N) = sep / (2 sin(pi / N))`` when needed (e.g. about
    3.06 m for N = 64 at 0.3 m). The radius is capped so the circle stays ``spawn_margin`` inside the walls;
    construction fails if even the cap is too small. Obstacles from ``sim.world`` are not moved out of the
    way; keep ``max_count: 0`` (the default) for the standard benchmark.
    """

    def __init__(self, cfg: DictConfig, sim: SwarmSim) -> None:
        super().__init__(cfg, sim)
        N = sim.num_drones
        bmin, bmax = sim.world.bounds_min, sim.world.bounds_max
        self.center_xy = 0.5 * (bmin[:2] + bmax[:2])
        self.r_lo, self.r_hi = (float(x) for x in cfg.circle_radius_range)
        self.h_lo, self.h_hi = (float(x) for x in cfg.height_range)
        sep = float(cfg.spawn_min_separation)
        self.r_cap = float(((bmax[:2] - bmin[:2]) / 2).min().item()) - float(cfg.spawn_margin)
        self.r_min_n = sep / (2 * math.sin(math.pi / N)) if N > 1 else 0.0
        if self.r_min_n > self.r_cap:
            raise ValueError(
                f"circle for N={N} needs R >= {self.r_min_n:.2f} m but the arena allows {self.r_cap:.2f} m"
            )
        self.angles = 2 * math.pi * torch.arange(N, device=sim.device, dtype=torch.float32) / N  # [N]

    def sample_episode(self, sim: SwarmSim) -> tuple[Tensor, Tensor]:
        """Circle spawns and antipodal goals, ``[E, N, 3]`` each."""
        E, g, dev = sim.num_envs, sim.gen, sim.device
        r = self.r_lo + (self.r_hi - self.r_lo) * torch.rand(E, 1, generator=g, device=dev)
        r = r.clamp(min=self.r_min_n, max=self.r_cap)
        h = self.h_lo + (self.h_hi - self.h_lo) * torch.rand(E, 1, generator=g, device=dev)
        phase = 2 * math.pi * torch.rand(E, 1, generator=g, device=dev)
        ang = phase + self.angles[None, :]  # [E, N]
        offset = torch.stack([r * torch.cos(ang), r * torch.sin(ang)], dim=-1)  # [E, N, 2]
        z = h.expand_as(ang)[..., None]
        spawn = torch.cat([self.center_xy + offset, z], dim=-1)
        goals = torch.cat([self.center_xy - offset, z], dim=-1)
        return spawn, goals
