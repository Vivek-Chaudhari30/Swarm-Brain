"""Boids (Reynolds) with goal attraction: separation, alignment, cohesion over the K heard neighbours."""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import Tensor

from swarm_brain.baselines import preferred_velocity, to_action, wall_push


class Boids:
    """``v = v_pref + w_sep * sep + w_ali * ali + w_coh * coh + obstacle/wall push``, speed-limited.

    - separation: ``-sum_j p_j / |p_j|^2`` over neighbours closer than ``r_sep``
    - alignment: mean neighbour relative velocity (steers toward the local mean velocity)
    - cohesion: mean neighbour relative position

    Args:
        sim_cfg: ``sim`` config (uses ``controller.v_max``).
    """

    name = "boids"

    def __init__(
        self,
        sim_cfg: DictConfig,
        goal_gain: float = 2.0,
        w_sep: float = 0.15,
        r_sep: float = 0.6,
        w_ali: float = 0.1,
        w_coh: float = 0.02,
        k_obstacle: float = 0.15,
        r_obstacle: float = 0.5,
        k_wall: float = 0.1,
        d0_wall: float = 0.4,
    ) -> None:
        self.v_max = float(sim_cfg.controller.v_max)
        self.radius = float(sim_cfg.drone.radius)
        self.goal_gain = goal_gain
        self.w_sep, self.r_sep, self.w_ali, self.w_coh = w_sep, r_sep, w_ali, w_coh
        self.k_o, self.r_o = k_obstacle, r_obstacle
        self.k_w, self.d0_w = k_wall, d0_wall

    def __call__(self, obs: dict[str, Tensor]) -> Tensor:
        """``[E, N, 3]`` actions from the local observation."""
        s = obs["self"]
        v = preferred_velocity(s[..., 3:6], self.v_max, self.goal_gain)
        m = obs["neighbour_mask"].float()  # [E, N, K]
        p, rv = obs["neighbours"][..., 0:3], obs["neighbours"][..., 3:6]
        d2 = (p**2).sum(-1).clamp(min=1e-6)
        close = m * (d2 < self.r_sep**2).float()
        sep = -(close[..., None] * p / d2[..., None]).sum(-2)
        cnt = m.sum(-1, keepdim=True).clamp(min=1.0)
        ali = (m[..., None] * rv).sum(-2) / cnt
        coh = (m[..., None] * p).sum(-2) / cnt
        v = v + self.w_sep * sep + self.w_ali * ali + self.w_coh * coh

        if obs["obstacles"].shape[-2] > 0:
            rel = obs["obstacles"][..., 0:2]
            gap = (rel.norm(dim=-1) - obs["obstacles"][..., 2] - self.radius).clamp(min=1e-3)
            w = obs["obstacle_mask"] * (gap < self.r_o).float() / gap**2
            push = -(w[..., None] * rel / rel.norm(dim=-1, keepdim=True).clamp(min=1e-4)).sum(-2) * self.k_o
            v = v + torch.cat([push, torch.zeros_like(push[..., :1])], dim=-1)

        v = v + wall_push(s[..., 7:13], self.d0_w, self.k_w)
        return to_action(v, self.v_max)
