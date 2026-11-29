"""Shared decentralized actor: local obs -> tanh-squashed Gaussian over normalized velocity commands."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from swarm_brain.algos.normalizers import ObsNormalizer
from swarm_brain.policy.encoders import LocalEncoder, layer_init

LOG2 = math.log(2.0)


def tanh_log_det(u: Tensor) -> Tensor:
    """``sum log(1 - tanh(u)^2)`` over the last dim, numerically stable. ``[..., A] -> [...]``."""
    return (2.0 * (LOG2 - u - F.softplus(-2.0 * u))).sum(-1)


class Actor(nn.Module):
    """``u ~ N(mu(o), diag(sigma^2))``, ``a = tanh(u)`` in ``[-1, 1]^3``; the env scales ``a`` by ``v_max``.

    ``log_std`` is a state-independent parameter. The buffer stores the pre-squash sample ``u`` so log-probs
    are recomputed exactly (no ``atanh`` of saturated actions). Entropy is that of the Gaussian over ``u``
    (the squashed distribution has no closed form); it is the usual PPO-with-tanh surrogate.

    Args:
        encoder: ``LocalEncoder``. action_dim: 3. init_log_std: initial log sigma.
        normalizer: optional ``ObsNormalizer`` applied to inputs (kept inside the module for export).
    """

    def __init__(
        self,
        encoder: LocalEncoder,
        action_dim: int = 3,
        init_log_std: float = -0.5,
        normalizer: ObsNormalizer | None = None,
    ) -> None:
        super().__init__()
        self.normalizer = normalizer
        self.encoder = encoder
        self.mean_head = layer_init(nn.Linear(encoder.out_dim, action_dim), 0.01)
        self.log_std = nn.Parameter(torch.full((action_dim,), float(init_log_std)))

    def forward(self, obs: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Gaussian parameters: ``mean [*, A]`` and ``log_std [A]`` for leading dims ``*`` (e.g. E, N)."""
        if self.normalizer is not None:
            obs = self.normalizer(obs)
        return self.mean_head(self.encoder(obs)), self.log_std

    def log_prob(self, mean: Tensor, log_std: Tensor, u: Tensor) -> Tensor:
        """Log-density of ``a = tanh(u)``: ``[*, A] -> [*]``."""
        gauss = (-0.5 * ((u - mean) / log_std.exp()) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        return gauss - tanh_log_det(u)

    @torch.no_grad()
    def act(
        self, obs: dict[str, Tensor], deterministic: bool = False, generator: torch.Generator | None = None
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Sample actions.

        Returns:
            ``action [*, A]`` in ``[-1, 1]``, pre-squash ``u [*, A]``, ``log_prob [*]``.
        """
        mean, log_std = self(obs)
        if deterministic:
            u = mean
        else:
            noise = torch.randn(mean.shape, generator=generator, device=mean.device, dtype=mean.dtype)
            u = mean + log_std.exp() * noise
        return torch.tanh(u), u, self.log_prob(mean, log_std, u)

    def evaluate(self, obs: dict[str, Tensor], u: Tensor) -> tuple[Tensor, Tensor]:
        """Log-prob of stored ``u`` and Gaussian entropy, both ``[*]`` (differentiable)."""
        mean, log_std = self(obs)
        entropy = (0.5 + 0.5 * math.log(2 * math.pi) + log_std).sum().expand(mean.shape[:-1])
        return self.log_prob(mean, log_std, u), entropy
