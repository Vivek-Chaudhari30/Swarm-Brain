"""Classical baselines: same normalized velocity actions ``[E, N, 3]`` in ``[-1, 1]`` as the policy.

They read the *same local observation* as the learned actor (raw, unnormalized), so they face identical
information limits: comm radius, packet loss, latency, K nearest neighbours, M nearest obstacles.

Observation layout used here (see ``swarm_brain.envs.swarm_env``): ``self[..., 0:3]`` velocity,
``3:6`` goal offset, ``6`` height, ``7:13`` distances to the faces ``(x-xmin, y-ymin, z-zmin, xmax-x,
ymax-y, zmax-z)`` clipped at ``wall_clip``; ``neighbours[..., 0:3]`` relative position, ``3:6`` relative
velocity; ``obstacles[..., 0:2]`` relative xy, ``2`` radius.
"""

from __future__ import annotations

from typing import Protocol

import torch
from omegaconf import DictConfig
from torch import Tensor

from swarm_brain.utils.tensor import clip_norm

# +1 pushes away from the min faces (x, y, z), -1 away from the max faces
FACE_AXIS = torch.tensor([0, 1, 2, 0, 1, 2])
FACE_SIGN = torch.tensor([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])


class Baseline(Protocol):
    """``actions = baseline(obs)``: ``[E, N, 3]`` in ``[-1, 1]``."""

    name: str

    def __call__(self, obs: dict[str, Tensor]) -> Tensor: ...


def preferred_velocity(goal_offset: Tensor, v_max: float, gain: float) -> Tensor:
    """Goal-seeking velocity ``clip_norm(gain * goal_offset, v_max)`` (slows down within ``v_max/gain`` m)."""
    return clip_norm(gain * goal_offset, v_max)


def wall_push(walls: Tensor, d0: float, gain: float) -> Tensor:
    """Potential-field push away from arena faces closer than ``d0``.

    Args:
        walls: ``[..., 6]`` face distances. Returns ``[..., 3]``.
    """
    mag = gain * torch.relu(1.0 / walls.clamp(min=1e-3) - 1.0 / d0)  # [..., 6]
    signed = mag * FACE_SIGN.to(walls.device)
    out = torch.zeros(*walls.shape[:-1], 3, device=walls.device, dtype=walls.dtype)
    return out.index_add(-1, FACE_AXIS.to(walls.device), signed)


def to_action(v: Tensor, v_max: float) -> Tensor:
    """Velocity (m/s) -> normalized action in ``[-1, 1]^3`` (speed-limited to ``v_max``)."""
    return (clip_norm(v, v_max) / v_max).clamp(-1.0, 1.0)


def make_baseline(name: str, sim_cfg: DictConfig) -> Baseline:
    """Build ``boids``, ``apf`` or ``rvo`` (sampling reciprocal velocity obstacles, see ``orca.py``)."""
    from swarm_brain.baselines.apf import APF
    from swarm_brain.baselines.boids import Boids
    from swarm_brain.baselines.orca import SamplingRVO

    table = {"boids": Boids, "apf": APF, "rvo": SamplingRVO}
    if name not in table:
        raise ValueError(f"unknown baseline {name!r}; choose from {sorted(table)}")
    return table[name](sim_cfg)
