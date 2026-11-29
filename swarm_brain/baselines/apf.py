"""Artificial potential fields: goal attraction + repulsion from neighbours, obstacles and arena faces."""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import Tensor

from swarm_brain.baselines import preferred_velocity, to_action, wall_push


class APF:
    """``v = v_pref + sum_j k_n (1/d - 1/d0) / d^2 * (-p_j/d) + obstacle and wall terms``, speed-limited.

    Neighbour distance is measured between surfaces (centre distance minus ``2 * radius``).

    Args:
        sim_cfg: ``sim`` config (uses ``controller.v_max`` and ``drone.radius``).
    """

    name = "apf"

    def __init__(
        self,
        sim_cfg: DictConfig,
        goal_gain: float = 2.0,
        k_neighbour: float = 0.08,
        d0_neighbour: float = 0.6,
        k_obstacle: float = 0.08,
        d0_obstacle: float = 0.5,
        k_wall: float = 0.1,
        d0_wall: float = 0.4,
    ) -> None:
        self.v_max = float(sim_cfg.controller.v_max)
        self.radius = float(sim_cfg.drone.radius)
        self.goal_gain = goal_gain
        self.k_n, self.d0_n = k_neighbour, d0_neighbour
        self.k_o, self.d0_o = k_obstacle, d0_obstacle
        self.k_w, self.d0_w = k_wall, d0_wall

    def __call__(self, obs: dict[str, Tensor]) -> Tensor:
        """``[E, N, 3]`` actions from the local observation."""
        s = obs["self"]
        v = preferred_velocity(s[..., 3:6], self.v_max, self.goal_gain)

        p = obs["neighbours"][..., 0:3]  # [E, N, K, 3]
        d = p.norm(dim=-1).clamp(min=1e-4)
        gap = (d - 2 * self.radius).clamp(min=1e-3)
        mag = self.k_n * torch.relu(1.0 / gap - 1.0 / self.d0_n) / gap**2
        mag = mag * obs["neighbour_mask"]
        v = v - (mag[..., None] * p / d[..., None]).sum(-2)

        if obs["obstacles"].shape[-2] > 0:
            rel = obs["obstacles"][..., 0:2]  # [E, N, M, 2]
            dc = rel.norm(dim=-1).clamp(min=1e-4)
            gap_o = (dc - obs["obstacles"][..., 2] - self.radius).clamp(min=1e-3)
            mag_o = self.k_o * torch.relu(1.0 / gap_o - 1.0 / self.d0_o) / gap_o**2 * obs["obstacle_mask"]
            push = -(mag_o[..., None] * rel / dc[..., None]).sum(-2)
            v = v + torch.cat([push, torch.zeros_like(push[..., :1])], dim=-1)

        v = v + wall_push(s[..., 7:13], self.d0_w, self.k_w)
        return to_action(v, self.v_max)
