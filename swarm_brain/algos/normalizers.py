"""Running mean/std normalizers for observations and value targets.

Statistics live in module buffers so they are saved with checkpoints and exported with the actor. Updates are
masked weighted sums (no boolean indexing), so they never force a host sync.
"""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import Tensor, nn


class RunningMeanStd(nn.Module):
    """Per-feature running mean and variance (parallel Welford merge).

    Args:
        shape: feature shape, e.g. ``(16,)`` or ``()`` for scalars.
        eps: initial pseudo-count and variance floor.
        clip: normalized outputs are clamped to ``[-clip, clip]`` (None disables).
    """

    def __init__(self, shape: tuple[int, ...] = (), eps: float = 1e-4, clip: float | None = 10.0) -> None:
        super().__init__()
        self.shape = tuple(shape)
        self.eps = eps
        self.clip = clip
        self.register_buffer("mean", torch.zeros(self.shape))
        self.register_buffer("var", torch.ones(self.shape))
        self.register_buffer("count", torch.tensor(eps))

    @torch.no_grad()
    def update(self, x: Tensor, mask: Tensor | None = None) -> None:
        """Fold a batch into the statistics.

        Args:
            x: ``[..., *shape]``.
            mask: optional bool ``[...]`` (x without the feature dims); only True rows count.
        """
        nd = len(self.shape)
        flat = x.reshape(-1, *self.shape) if nd else x.reshape(-1)
        w = torch.ones(flat.shape[0], device=x.device) if mask is None else mask.reshape(-1).float()
        wb = w.view(-1, *([1] * nd))
        n = w.sum()
        safe_n = n.clamp(min=1.0)
        batch_mean = (flat * wb).sum(0) / safe_n
        batch_var = ((flat - batch_mean) ** 2 * wb).sum(0) / safe_n
        total = self.count + n
        delta = batch_mean - self.mean
        new_mean = self.mean + delta * n / total
        m2 = self.var * self.count + batch_var * n + delta**2 * self.count * n / total
        has = n > 0  # empty batch: keep stats (branch-free)
        self.mean.copy_(torch.where(has, new_mean, self.mean))
        self.var.copy_(torch.where(has, m2 / total, self.var))
        self.count.copy_(torch.where(has, total, self.count))

    def normalize(self, x: Tensor) -> Tensor:
        """``(x - mean) / sqrt(var + eps)``, clamped. Shape preserved."""
        y = (x - self.mean) / torch.sqrt(self.var + self.eps)
        return y.clamp(-self.clip, self.clip) if self.clip is not None else y

    def denormalize(self, y: Tensor) -> Tensor:
        """Inverse of ``normalize`` (without clipping)."""
        return y * torch.sqrt(self.var + self.eps) + self.mean


class ObsNormalizer(nn.Module):
    """Normalizers for every float observation field; padded (masked) slots are excluded from statistics.

    Fields: ``self [*, Ds]``, ``neighbours [*, K, 6]`` (mask ``neighbour_mask``), ``obstacles [*, M, 3]``
    (mask ``obstacle_mask``), ``state [*, Dstate]``. Rows of dead drones are excluded via ``alive``.
    Normalization is per feature, so it preserves permutation invariance over drones and neighbour slots.
    """

    FIELDS: ClassVar[dict[str, str | None]] = {
        "self": None,
        "neighbours": "neighbour_mask",
        "obstacles": "obstacle_mask",
        "state": None,
    }

    def __init__(self, dims: dict[str, int], enabled: bool = True) -> None:
        super().__init__()
        self.enabled = enabled
        self.rms = nn.ModuleDict({k: RunningMeanStd((dims[k],)) for k in self.FIELDS if k in dims})

    def forward(self, obs: dict[str, Tensor]) -> dict[str, Tensor]:
        """Return a shallow copy of ``obs`` with the float fields normalized (masks untouched)."""
        if not self.enabled:
            return obs
        out = dict(obs)
        for k, rms in self.rms.items():
            if k in obs:
                out[k] = rms.normalize(obs[k])
        return out

    @torch.no_grad()
    def update(self, obs: dict[str, Tensor]) -> None:
        """Update statistics from a batch of observations shaped ``[..., N, ...]``."""
        if not self.enabled:
            return
        alive = obs.get("alive")
        for k, rms in self.rms.items():
            if k not in obs:
                continue
            mask_key = self.FIELDS[k]
            mask = obs[mask_key] if mask_key is not None else alive
            if mask_key is not None and alive is not None:
                mask = mask & alive[..., None]
            rms.update(obs[k], mask)
