"""Local sensing: K nearest neighbours, M nearest obstacles, noise.

Neighbour features are relative to the observing drone, in the world frame:
``(p_j - p_i, v_j - v_i)``. Rows are sorted nearest first; invalid slots are zero with mask False.
"""

from __future__ import annotations

import torch
from torch import Tensor


def knn_neighbours(
    rel_pos: Tensor,
    rel_vel: Tensor,
    select_mask: Tensor,
    valid_mask: Tensor,
    k: int,
) -> tuple[Tensor, Tensor]:
    """K nearest neighbours by ``topk`` on the distance matrix.

    Args:
        rel_pos: ``[E, N, N, 3]``, ``rel_pos[e, i, j]`` = neighbour j relative to drone i.
        rel_vel: ``[E, N, N, 3]``, same convention.
        select_mask: ``[E, N, N]`` bool, pairs eligible for ranking. Must exclude self (``i == j``).
        valid_mask: ``[E, N, N]`` bool, pairs whose information is usable (applied after selection).
            Pass ``select_mask`` itself to select among usable pairs only.
        k: K, number of neighbour slots.

    Returns:
        ``feats [E, N, K, 6]`` float (zero-padded) and ``mask [E, N, K]`` bool.
        If ``N - 1 < K`` the trailing slots are always padding.
    """
    E, N = rel_pos.shape[:2]
    dist = torch.linalg.vector_norm(rel_pos, dim=-1).masked_fill(~select_mask, float("inf"))  # [E, N, N]
    kk = min(k, N)
    vals, idx = dist.topk(kk, dim=-1, largest=False)  # [E, N, kk]
    mask = torch.isfinite(vals) & valid_mask.gather(-1, idx)
    rel = torch.cat([rel_pos, rel_vel], dim=-1)  # [E, N, N, 6]
    feats = rel.gather(2, idx[..., None].expand(E, N, kk, 6)) * mask[..., None]
    if kk < k:
        feats = torch.cat([feats, feats.new_zeros(E, N, k - kk, 6)], dim=2)
        mask = torch.cat([mask, mask.new_zeros(E, N, k - kk)], dim=2)
    return feats, mask


def knn_obstacles(pos: Tensor, obstacles: Tensor, obstacle_mask: Tensor, m: int) -> tuple[Tensor, Tensor]:
    """M nearest cylinders by surface distance.

    Args:
        pos: ``[E, N, 3]`` drone positions.
        obstacles: ``[E, O, 3]`` ``(x, y, r)``. obstacle_mask: ``[E, O]`` bool.
        m: M, number of obstacle slots.

    Returns:
        ``feats [E, N, M, 3]`` = ``(x_obs - x, y_obs - y, r)`` (zero-padded) and ``mask [E, N, M]`` bool.
    """
    E, N, _ = pos.shape
    O = obstacles.shape[1]
    if O == 0 or m == 0:
        return pos.new_zeros(E, N, m, 3), torch.zeros(E, N, m, dtype=torch.bool, device=pos.device)
    rel_xy = obstacles[:, None, :, :2] - pos[:, :, None, :2]  # [E, N, O, 2]
    surface = torch.linalg.vector_norm(rel_xy, dim=-1) - obstacles[:, None, :, 2]
    surface = surface.masked_fill(~obstacle_mask[:, None, :], float("inf"))
    mm = min(m, O)
    vals, idx = surface.topk(mm, dim=-1, largest=False)  # [E, N, mm]
    mask = torch.isfinite(vals)
    radius = obstacles[:, None, :, 2:3].expand(E, N, O, 1)
    rel = torch.cat([rel_xy, radius], dim=-1)  # [E, N, O, 3]
    feats = rel.gather(2, idx[..., None].expand(E, N, mm, 3)) * mask[..., None]
    if mm < m:
        feats = torch.cat([feats, feats.new_zeros(E, N, m - mm, 3)], dim=2)
        mask = torch.cat([mask, mask.new_zeros(E, N, m - mm)], dim=2)
    return feats, mask


def add_noise(x: Tensor, std: float, gen: torch.Generator, mask: Tensor | None = None) -> Tensor:
    """Add i.i.d. Gaussian noise ``N(0, std^2)``; entries where ``mask`` is False stay unchanged.

    Args:
        x: ``[..., D]``. mask: optional bool broadcastable to ``x[..., 0]`` (e.g. ``[E, N, K]``).
    """
    if std <= 0:
        return x
    noise = std * torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype)
    if mask is not None:
        noise = noise * mask[..., None]
    return x + noise
