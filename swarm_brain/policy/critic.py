"""Critics: centralized (MAPPO) attention over all drones' global states, and local (IPPO) ablation.

Both return a *normalized* value per drone ``[..., N]``; the algorithm denormalizes with its value normalizer.
"""

from __future__ import annotations

from torch import Tensor, nn

from swarm_brain.algos.normalizers import ObsNormalizer
from swarm_brain.policy.encoders import LocalEncoder, MaskedMultiHeadAttention, layer_init, mlp

ALIVE_INDEX = 9  # column of the alive flag in the env's global state (pos 3, vel 3, goal 3, alive 1, ...)


class AttentionBlock(nn.Module):
    """Pre-norm transformer block with masked self-attention over drones."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = MaskedMultiHeadAttention(dim, heads)
        self.ln2 = nn.LayerNorm(dim)
        self.ff = mlp(dim, 2 * dim, dim, out_act=False)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        """x: ``[B, N, D]``; mask: ``[B, N]`` bool (alive). Returns ``[B, N, D]``."""
        h = self.ln1(x)
        x = x + self.attn(h, h, mask)
        return x + self.ff(self.ln2(x))


class CentralCritic(nn.Module):
    """Value per drone from all drones' global states (used in training only).

    Each drone's state is embedded, then ``layers`` masked self-attention blocks (keys restricted to alive
    drones) mix information across the swarm; a head reads one value per drone token. Equivariant to drone
    permutations and defined for any N.

    Args:
        state_dim: global state features per drone (13). hidden, heads, layers: architecture.
        normalizer: optional ``ObsNormalizer`` (uses its ``state`` statistics).
    """

    def __init__(
        self, state_dim: int, hidden: int, heads: int, layers: int, normalizer: ObsNormalizer | None = None
    ) -> None:
        super().__init__()
        self.normalizer = normalizer
        self.embed = mlp(state_dim, hidden, hidden)
        self.blocks = nn.ModuleList([AttentionBlock(hidden, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(hidden)
        self.head = layer_init(nn.Linear(hidden, 1), 1.0)

    def forward(self, obs: dict[str, Tensor]) -> Tensor:
        """``obs["state"]`` ``[*, N, Dstate]`` (other keys ignored) -> ``[*, N]`` normalized values."""
        state = obs["state"]
        alive = state[..., ALIVE_INDEX] > 0.5
        if self.normalizer is not None:
            state = self.normalizer({"state": state})["state"]
        lead = state.shape[:-2]
        N, D = state.shape[-2:]
        x = self.embed(state.reshape(-1, N, D))
        m = alive.reshape(-1, N)
        for blk in self.blocks:
            x = blk(x, m)
        return self.head(self.ln(x)).squeeze(-1).reshape(*lead, N)


class LocalCritic(nn.Module):
    """IPPO ablation: value per drone from that drone's local observation only."""

    def __init__(self, encoder: LocalEncoder, normalizer: ObsNormalizer | None = None) -> None:
        super().__init__()
        self.normalizer = normalizer
        self.encoder = encoder
        self.head = layer_init(nn.Linear(encoder.out_dim, 1), 1.0)

    def forward(self, obs: dict[str, Tensor]) -> Tensor:
        """Args: local obs fields ``[*, N, ...]``. Returns ``[*, N]`` normalized values."""
        if self.normalizer is not None:
            obs = self.normalizer(obs)
        return self.head(self.encoder(obs)).squeeze(-1)
