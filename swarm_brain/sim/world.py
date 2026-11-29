"""Arena, obstacles, wind, and collision-free position sampling.

Ground plane is z = 0. Obstacles are vertical cylinders from the ground to the ceiling, stored as
``[E, O, 3]`` rows of ``(x, y, radius)`` with a validity mask ``[E, O]`` (O = padded slot count).
"""

from __future__ import annotations

import torch
from omegaconf import DictConfig
from torch import Tensor


class World:
    """Per-world static geometry and the OU wind process.

    Args:
        cfg: ``sim.world`` config node (bounds, obstacles, wind).
        num_envs: E.
        device: torch device.
    """

    def __init__(self, cfg: DictConfig, num_envs: int, device: torch.device) -> None:
        self.num_envs = num_envs
        self.device = device
        self.bounds_min = torch.tensor(list(cfg.bounds_min), dtype=torch.float32, device=device)  # [3]
        self.bounds_max = torch.tensor(list(cfg.bounds_max), dtype=torch.float32, device=device)  # [3]
        if bool((self.bounds_max <= self.bounds_min).any()):
            raise ValueError("bounds_max must exceed bounds_min on every axis")

        ob = cfg.obstacles
        self.max_obstacles = int(ob.max_count)
        self.obstacle_count_range = (int(ob.count_range[0]), int(ob.count_range[1]))
        self.obstacle_radius_range = (float(ob.radius_range[0]), float(ob.radius_range[1]))
        if self.obstacle_count_range[1] > self.max_obstacles:
            raise ValueError("obstacles.count_range upper bound exceeds max_count")
        self.obstacles = torch.zeros(num_envs, self.max_obstacles, 3, device=device)  # [E, O, 3]
        self.obstacle_mask = torch.zeros(num_envs, self.max_obstacles, dtype=torch.bool, device=device)

        w = cfg.wind
        self.wind_enabled = bool(w.enabled)
        self.wind_theta = float(w.theta)
        self.wind_sigma = float(w.sigma)
        self.wind_mu = torch.tensor(list(w.mu), dtype=torch.float32, device=device)  # [3]
        self.wind = torch.zeros(num_envs, 3, device=device)  # [E, 3] acceleration, m/s^2

    # ------------------------------------------------------------------ reset / step
    def reset(self, env_mask: Tensor, gen: torch.Generator) -> None:
        """Re-sample obstacles and reset wind for masked worlds only.

        Args:
            env_mask: ``[E]`` bool.
            gen: generator on ``self.device``.
        """
        E, O = self.num_envs, self.max_obstacles
        if O > 0:
            lo, hi = self.obstacle_count_range
            count = torch.randint(lo, hi + 1, (E,), generator=gen, device=self.device)
            valid = torch.arange(O, device=self.device)[None, :] < count[:, None]  # [E, O]
            rmin, rmax = self.obstacle_radius_range
            r = rmin + (rmax - rmin) * torch.rand(E, O, 1, generator=gen, device=self.device)
            span = (self.bounds_max[:2] - self.bounds_min[:2]) - 2 * r  # keep cylinders inside walls
            xy = self.bounds_min[:2] + r + span * torch.rand(E, O, 2, generator=gen, device=self.device)
            new = torch.cat([xy, r], dim=-1)
            self.obstacles = torch.where(env_mask[:, None, None], new, self.obstacles)
            self.obstacle_mask = torch.where(env_mask[:, None], valid, self.obstacle_mask)
        self.wind = torch.where(env_mask[:, None], self.wind_mu.expand(E, 3), self.wind)

    def step_wind(self, dt: float, gen: torch.Generator) -> Tensor:
        """Advance the Ornstein–Uhlenbeck wind by ``dt`` and return it.

        ``w <- w + theta (mu - w) dt + sigma sqrt(dt) xi``, ``xi ~ N(0, I)``.

        Returns:
            ``[E, 3]`` wind acceleration, m/s^2 (zeros when disabled).
        """
        if not self.wind_enabled:
            return self.wind
        noise = torch.randn(self.num_envs, 3, generator=gen, device=self.device)
        self.wind = (
            self.wind
            + self.wind_theta * (self.wind_mu - self.wind) * dt
            + self.wind_sigma * (dt**0.5) * noise
        )
        return self.wind


def make_grid(lo: Tensor, hi: Tensor, spacing: float) -> Tensor:
    """Cell centres of a regular 3D grid inside the box ``[lo, hi]``.

    Args:
        lo, hi: ``[3]`` box corners, m.
        spacing: cell size, m.

    Returns:
        ``[G, 3]`` cell centres.
    """
    axes = []
    for d in range(3):
        n = max(int(torch.floor((hi[d] - lo[d]) / spacing).item()), 1)
        start = lo[d] + 0.5 * ((hi[d] - lo[d]) - (n - 1) * spacing)
        axes.append(start + spacing * torch.arange(n, dtype=torch.float32, device=lo.device))
    gx, gy, gz = torch.meshgrid(*axes, indexing="ij")
    return torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)


def sample_grid_positions(
    cells: Tensor,
    num: int,
    num_envs: int,
    gen: torch.Generator,
    jitter: float = 0.0,
    obstacles: Tensor | None = None,
    obstacle_mask: Tensor | None = None,
    clearance: float = 0.0,
) -> Tensor:
    """Pick ``num`` distinct grid cells per world (uniformly at random) and jitter them.

    Distinct cells plus jitter ``< (spacing - d_min) / 2`` guarantee a minimum pairwise separation of
    ``d_min`` with a fixed cost and no rejection loop. Cells whose centre lies within
    ``obstacle_radius + clearance`` of a valid obstacle axis are only picked if no free cells remain.

    Args:
        cells: ``[G, 3]`` candidate cell centres (``G >= num``).
        num: positions per world.
        num_envs: E.
        gen: generator on the cells' device.
        jitter: half-width of the uniform jitter per axis, m.
        obstacles: optional ``[E, O, 3]`` ``(x, y, r)``.
        obstacle_mask: optional ``[E, O]`` bool.
        clearance: extra horizontal clearance from obstacles, m.

    Returns:
        ``[E, num, 3]`` positions.
    """
    G = cells.shape[0]
    if num > G:
        raise ValueError(f"need {num} cells but grid has only {G}")
    device = cells.device
    keys = torch.rand(num_envs, G, generator=gen, device=device)  # [E, G]
    if obstacles is not None and obstacle_mask is not None and obstacles.shape[1] > 0:
        d = torch.linalg.vector_norm(
            cells[None, :, None, :2] - obstacles[:, None, :, :2], dim=-1
        )  # [E, G, O]
        blocked = ((d < obstacles[:, None, :, 2] + clearance) & obstacle_mask[:, None, :]).any(-1)
        keys = keys - 2.0 * blocked.float()  # blocked cells rank last
    idx = keys.topk(num, dim=-1).indices  # [E, num]
    pos = cells[idx]  # [E, num, 3]
    if jitter > 0:
        pos = pos + jitter * (2 * torch.rand(num_envs, num, 3, generator=gen, device=device) - 1)
    return pos
