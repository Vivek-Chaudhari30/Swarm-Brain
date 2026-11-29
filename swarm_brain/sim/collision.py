"""Vectorized collision detection. Pure functions over ``[E, N, ...]`` tensors, no loops."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class CollisionFlags:
    """Per-drone collision flags for one check (or OR-accumulated over substeps).

    All flags are ``[E, N]`` bool; ``drone_contacts`` is ``[E, N]`` int64 (drones touching this one).
    ``near_miss`` is the optional safety-ellipsoid violation (architecture.md §10.4); it is a metric and
    penalty signal only and is not part of ``any``.
    """

    drone_drone: Tensor
    drone_obstacle: Tensor
    ground: Tensor
    out_of_bounds: Tensor
    near_miss: Tensor
    drone_contacts: Tensor

    @property
    def any(self) -> Tensor:
        """``[E, N]`` bool: any physical collision (drone, obstacle, ground, bounds)."""
        return self.drone_drone | self.drone_obstacle | self.ground | self.out_of_bounds

    def merge(self, other: CollisionFlags) -> CollisionFlags:
        """OR flags and take the max contact count (accumulation across physics substeps)."""
        return CollisionFlags(
            drone_drone=self.drone_drone | other.drone_drone,
            drone_obstacle=self.drone_obstacle | other.drone_obstacle,
            ground=self.ground | other.ground,
            out_of_bounds=self.out_of_bounds | other.out_of_bounds,
            near_miss=self.near_miss | other.near_miss,
            drone_contacts=torch.maximum(self.drone_contacts, other.drone_contacts),
        )

    def counts(self) -> dict[str, Tensor]:
        """Number of drones per world with each flag set: dict of ``[E]`` int64."""
        return {
            "drone_drone": self.drone_drone.sum(-1),
            "drone_obstacle": self.drone_obstacle.sum(-1),
            "ground": self.ground.sum(-1),
            "out_of_bounds": self.out_of_bounds.sum(-1),
            "near_miss": self.near_miss.sum(-1),
            "any": self.any.sum(-1),
        }

    @staticmethod
    def empty(num_envs: int, num_drones: int, device: torch.device) -> CollisionFlags:
        """All-false flags of shape ``[E, N]``."""
        z = torch.zeros(num_envs, num_drones, dtype=torch.bool, device=device)
        return CollisionFlags(
            z, z, z, z, z, torch.zeros(num_envs, num_drones, dtype=torch.long, device=device)
        )


def pairwise(x: Tensor) -> tuple[Tensor, Tensor]:
    """Pairwise offsets and distances.

    Args:
        x: ``[E, N, D]``.

    Returns:
        ``diff[e, i, j] = x[e, j] - x[e, i]`` with shape ``[E, N, N, D]`` and ``dist`` ``[E, N, N]``.
    """
    diff = x[:, None, :, :] - x[:, :, None, :]
    return diff, torch.linalg.vector_norm(diff, dim=-1)


def detect_collisions(
    pos: Tensor,
    alive: Tensor,
    radius: float,
    obstacles: Tensor,
    obstacle_mask: Tensor,
    bounds_min: Tensor,
    bounds_max: Tensor,
    ellipsoid: tuple[float, float] | None = None,
    check: dict[str, bool] | None = None,
) -> CollisionFlags:
    """Detect all collision types for alive drones.

    - drone–drone: centre distance ``< 2 * radius`` (both alive, ``i != j``)
    - drone–obstacle: horizontal distance to a valid cylinder axis ``< r_obs + radius``
    - ground: ``z < radius`` (ground plane at z = 0)
    - out of bounds: centre outside the x/y walls or above the ceiling
    - near miss (optional): ``sqrt(dxy^2 / h^2 + dz^2 / v^2) < 1`` with ``ellipsoid = (h, v)``,
      the full horizontal / vertical separation thresholds.

    Args:
        pos: ``[E, N, 3]``. alive: ``[E, N]`` bool (dead drones never collide).
        radius: drone radius, m.
        obstacles: ``[E, O, 3]`` ``(x, y, r)``; obstacle_mask: ``[E, O]`` bool.
        bounds_min, bounds_max: ``[3]``.
        ellipsoid: ``(h, v)`` or None to disable near-miss detection.
        check: optional per-type enable switches (keys as in ``sim.collision`` config).

    Returns:
        ``CollisionFlags`` with ``[E, N]`` tensors.
    """
    check = check or {}
    _E, N, _ = pos.shape
    device = pos.device
    eye = torch.eye(N, dtype=torch.bool, device=device)
    pair_alive = alive[:, :, None] & alive[:, None, :] & ~eye  # [E, N, N]

    diff, dist = pairwise(pos)
    contact = (dist < 2 * radius) & pair_alive
    contacts = contact.sum(-1)
    dd = contact.any(-1) if check.get("drone_drone", True) else torch.zeros_like(alive)

    if obstacles.shape[1] > 0 and check.get("drone_obstacle", True):
        d_obs = torch.linalg.vector_norm(pos[:, :, None, :2] - obstacles[:, None, :, :2], dim=-1)  # [E, N, O]
        do = ((d_obs < obstacles[:, None, :, 2] + radius) & obstacle_mask[:, None, :]).any(-1) & alive
    else:
        do = torch.zeros_like(alive)

    ground = (pos[..., 2] < radius) & alive if check.get("ground", True) else torch.zeros_like(alive)
    if check.get("out_of_bounds", True):
        outside_xy = ((pos[..., :2] < bounds_min[:2]) | (pos[..., :2] > bounds_max[:2])).any(-1)
        oob = (outside_xy | (pos[..., 2] > bounds_max[2])) & alive
    else:
        oob = torch.zeros_like(alive)

    if ellipsoid is not None:
        h, v = ellipsoid
        scaled = (diff[..., 0] ** 2 + diff[..., 1] ** 2) / h**2 + diff[..., 2] ** 2 / v**2
        near = ((scaled < 1.0) & pair_alive).any(-1)
    else:
        near = torch.zeros_like(alive)

    return CollisionFlags(dd, do, ground, oob, near, contacts)
