"""Small tensor helpers shared across modules."""

from __future__ import annotations

import torch
from torch import Tensor


def clip_norm(x: Tensor, max_norm: float, eps: float = 1e-8) -> Tensor:
    """Scale vectors down so their L2 norm is at most ``max_norm``.

    Args:
        x: ``[..., D]`` vectors.
        max_norm: maximum allowed norm (> 0).

    Returns:
        ``[..., D]`` with ``||out|| <= max_norm``; vectors already inside are unchanged.
    """
    norm = x.norm(dim=-1, keepdim=True)
    scale = torch.clamp(max_norm / (norm + eps), max=1.0)
    return x * scale
