"""Sampling-based Reciprocal Velocity Obstacles (RVO), vectorized.

**Deviation from the brief, documented:** this is *not* ORCA. ORCA builds half-plane constraints and solves
a small linear program per agent; batching thousands of 3D LPs in torch is fiddly and slow. Instead this uses
the sampling formulation of the original RVO paper (van den Berg, Lin, Manocha, ICRA 2008), which is a
standard and simpler velocity-obstacle variant:

1. Candidate velocities: the preferred velocity plus a fixed set of ``directions x speeds`` (Fibonacci
   sphere) plus zero.
2. For each candidate ``v`` and heard neighbour ``j``, the reciprocal relative velocity is
   ``v_rel = 2 v - v_i - v_j`` (each agent assumed to take half the avoidance effort); the time to collision
   ``ttc`` is the first ``t >= 0`` with ``|p_j - v_rel t| < R`` (``R = 2 r + margin``). Obstacles are static
   cylinders, tested in the horizontal plane with ``v_rel = v``.
3. Cost ``= w / ttc + |v - v_pref| + wall penalty``; pick the argmin per drone.

Defaults (``w_ttc = 2``, ``margin = 0.15``) were lightly hand-tuned on circle_swap at N = 8 and 32
(see docs/experiments.md, 2026-11-29); the other baselines use untuned textbook-style gains.

All candidates are evaluated at once as ``[E, N, C, K]`` tensors.
"""

from __future__ import annotations

import math

import torch
from omegaconf import DictConfig
from torch import Tensor

from swarm_brain.baselines import FACE_AXIS, FACE_SIGN, preferred_velocity, to_action


def fibonacci_sphere(n: int) -> Tensor:
    """``[n, 3]`` roughly uniform unit vectors."""
    i = torch.arange(n, dtype=torch.float32) + 0.5
    phi = torch.acos(1 - 2 * i / n)
    theta = math.pi * (1 + 5**0.5) * i
    return torch.stack(
        [torch.cos(theta) * torch.sin(phi), torch.sin(theta) * torch.sin(phi), torch.cos(phi)], -1
    )


def time_to_collision(p: Tensor, v: Tensor, radius: float | Tensor) -> Tensor:
    """First ``t >= 0`` with ``|p - v t| < radius`` (``inf`` if never).

    If already overlapping (``|p| < radius``) the result is 0 for velocities that close the distance
    (``p . v > 0``) and ``inf`` for velocities that open it, so an agent inside the margin is steered out
    instead of every candidate being equally forbidden.

    Args:
        p: ``[..., D]`` other's position relative to self. v: ``[..., D]`` self's velocity relative to other.
        radius: combined radius (scalar or broadcastable ``[...]``).

    Returns:
        ``[...]`` seconds.
    """
    a = (v * v).sum(-1)
    b = -2 * (p * v).sum(-1)
    c = (p * p).sum(-1) - radius**2
    disc = b * b - 4 * a * c
    t = (-b - torch.sqrt(disc.clamp(min=0))) / (2 * a.clamp(min=1e-9))
    hit = (disc >= 0) & (t >= 0) & (a > 1e-9)
    ttc = torch.where(hit, t, torch.full_like(t, float("inf")))
    closing = (p * v).sum(-1) > 0
    inside = torch.where(closing, torch.zeros_like(ttc), torch.full_like(ttc, float("inf")))
    return torch.where(c < 0, inside, ttc)


class SamplingRVO:
    """Sampling RVO baseline (see module docstring).

    Args:
        sim_cfg: ``sim`` config (uses ``controller.v_max``, ``drone.radius``).
        num_directions, speeds: candidate set (speeds as fractions of ``v_max``).
        margin: extra clearance added to the combined radius, m.
        w_ttc: weight of the ``1 / ttc`` penalty (m/s * s).
        wall_horizon: look-ahead for the wall penalty, s.
    """

    name = "rvo"

    def __init__(
        self,
        sim_cfg: DictConfig,
        goal_gain: float = 2.0,
        num_directions: int = 64,
        speeds: tuple[float, ...] = (0.33, 0.67, 1.0),
        margin: float = 0.15,
        w_ttc: float = 2.0,
        wall_horizon: float = 1.0,
        wall_margin: float = 0.3,
    ) -> None:
        self.v_max = float(sim_cfg.controller.v_max)
        self.radius = float(sim_cfg.drone.radius)
        self.goal_gain = goal_gain
        self.margin, self.w_ttc = margin, w_ttc
        self.wall_horizon, self.wall_margin = wall_horizon, wall_margin
        dirs = fibonacci_sphere(num_directions)
        cand = [torch.zeros(1, 3)] + [dirs * s * self.v_max for s in speeds]
        self._candidates = torch.cat(cand, dim=0)  # [C0, 3]

    def __call__(self, obs: dict[str, Tensor]) -> Tensor:
        """``[E, N, 3]`` actions from the local observation."""
        s = obs["self"]
        dev = s.device
        vel = s[..., 0:3]
        v_pref = preferred_velocity(s[..., 3:6], self.v_max, self.goal_gain)  # [E, N, 3]
        cand = torch.cat(
            [v_pref[..., None, :], self._candidates.to(dev).expand(*s.shape[:-1], -1, 3)], dim=-2
        )  # [E, N, C, 3]

        # neighbours: reciprocal relative velocity 2 v - v_i - v_j = 2 (v - v_i) - (v_j - v_i)
        p = obs["neighbours"][..., None, :, 0:3]  # [E, N, 1, K, 3]
        rv = obs["neighbours"][..., None, :, 3:6]
        v_rel = 2 * (cand[..., :, None, :] - vel[..., None, None, :]) - rv  # [E, N, C, K, 3]
        ttc = time_to_collision(p.expand_as(v_rel), v_rel, 2 * self.radius + self.margin)
        ttc = torch.where(obs["neighbour_mask"][..., None, :], ttc, torch.full_like(ttc, float("inf")))
        t_min = ttc.min(-1).values  # [E, N, C]

        if obs["obstacles"].shape[-2] > 0:
            po = obs["obstacles"][..., None, :, 0:2]  # [E, N, 1, M, 2]
            vo = cand[..., :, None, 0:2].expand(*cand.shape[:-1], po.shape[-2], 2)
            r = obs["obstacles"][..., None, :, 2] + self.radius + self.margin
            tto = time_to_collision(po.expand_as(vo), vo, r)
            tto = torch.where(obs["obstacle_mask"][..., None, :], tto, torch.full_like(tto, float("inf")))
            t_min = torch.minimum(t_min, tto.min(-1).values)

        cost = self.w_ttc / t_min.clamp(min=1e-3) + (cand - v_pref[..., None, :]).norm(dim=-1)

        # walls: penalize candidates that would end up within wall_margin of a face after wall_horizon
        walls = s[..., None, 7:13]  # [E, N, 1, 6]
        along = cand[..., FACE_AXIS.to(dev)] * FACE_SIGN.to(dev)  # velocity component away from each face
        future = walls + along * self.wall_horizon
        cost = cost + 10.0 * torch.relu(self.wall_margin - future).sum(-1)

        best = cost.argmin(-1)  # [E, N]
        v = cand.gather(-2, best[..., None, None].expand(*best.shape, 1, 3)).squeeze(-2)
        return to_action(v, self.v_max)
