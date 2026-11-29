"""Building blocks: MLPs, masked multi-head attention, and the local (per-drone) observation encoder.

The local encoder is permutation-invariant over neighbour and obstacle slots (attention pooling with the
drone's own embedding as the query) and works for any K, M, and any number of drones N, because it only
ever sees one drone's local view at a time.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def layer_init(layer: nn.Linear, gain: float = math.sqrt(2.0)) -> nn.Linear:
    """Orthogonal weight init, zero bias."""
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


def mlp(in_dim: int, hidden: int, out_dim: int, layers: int = 2, out_act: bool = True) -> nn.Sequential:
    """``layers`` Linear layers with ReLU between (and after, if ``out_act``)."""
    mods: list[nn.Module] = []
    d = in_dim
    for i in range(layers):
        last = i == layers - 1
        mods.append(layer_init(nn.Linear(d, out_dim if last else hidden)))
        if not last or out_act:
            mods.append(nn.ReLU())
        d = hidden
    return nn.Sequential(*mods)


class MaskedMultiHeadAttention(nn.Module):
    """Multi-head attention with a key mask; rows with no valid key return the output bias (never NaN).

    Args:
        dim: model width D (divisible by ``heads``).
        heads: number of heads H.
    """

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.heads = heads
        self.dh = dim // heads
        self.q = layer_init(nn.Linear(dim, dim), 1.0)
        self.k = layer_init(nn.Linear(dim, dim), 1.0)
        self.v = layer_init(nn.Linear(dim, dim), 1.0)
        self.o = layer_init(nn.Linear(dim, dim), 1.0)

    def forward(self, query: Tensor, kv: Tensor, mask: Tensor) -> Tensor:
        """Attend from queries to masked keys/values.

        Args:
            query: ``[B, Q, D]``. kv: ``[B, S, D]``. mask: ``[B, S]`` bool (True = valid key).

        Returns:
            ``[B, Q, D]``.
        """
        B, Q, D = query.shape
        S = kv.shape[1]
        H, dh = self.heads, self.dh
        q = self.q(query).view(B, Q, H, dh).transpose(1, 2)  # [B, H, Q, dh]
        k = self.k(kv).view(B, S, H, dh).transpose(1, 2)  # [B, H, S, dh]
        v = self.v(kv).view(B, S, H, dh).transpose(1, 2)
        scores = q @ k.transpose(-1, -2) / math.sqrt(dh)  # [B, H, Q, S]
        m = mask[:, None, None, :]
        scores = scores.masked_fill(~m, -1e9)  # finite fill: softmax stays NaN-free
        w = torch.softmax(scores, dim=-1) * m  # all-masked rows -> zero weights
        out = (w @ v).transpose(1, 2).reshape(B, Q, D)
        return self.o(out)


class LocalEncoder(nn.Module):
    """Encodes one drone's local observation into a feature vector.

    ``e_s = MLP(self)``; ``e_n = MLP(neighbour_k)``; ``e_o = MLP(obstacle_m)``;
    ``c_n = Attn(e_s, e_n, mask_n)``; ``c_o = Attn(e_s, e_o, mask_o)``; ``out = MLP([e_s, c_n, c_o])``.

    Args:
        self_dim, neighbour_dim, obstacle_dim: feature sizes (16, 6, 3).
        embed: embedding width. hidden: MLP width and output size. heads: attention heads.
    """

    def __init__(
        self, self_dim: int, neighbour_dim: int, obstacle_dim: int, embed: int, hidden: int, heads: int
    ) -> None:
        super().__init__()
        self.self_mlp = mlp(self_dim, hidden, embed)
        self.neighbour_mlp = mlp(neighbour_dim, hidden, embed)
        self.obstacle_mlp = mlp(obstacle_dim, hidden, embed)
        self.neighbour_attn = MaskedMultiHeadAttention(embed, heads)
        self.obstacle_attn = MaskedMultiHeadAttention(embed, heads)
        self.out = mlp(3 * embed, hidden, hidden)
        self.out_dim = hidden

    def forward(self, obs: dict[str, Tensor]) -> Tensor:
        """Encode.

        Args:
            obs: ``self [*, Ds]``, ``neighbours [*, K, 6]``, ``neighbour_mask [*, K]``,
                ``obstacles [*, M, 3]``, ``obstacle_mask [*, M]`` with any leading dims ``*``.

        Returns:
            ``[*, hidden]``.
        """
        s = obs["self"]
        lead = s.shape[:-1]
        s = s.reshape(-1, s.shape[-1])
        B = s.shape[0]
        nb = obs["neighbours"].reshape(B, -1, obs["neighbours"].shape[-1])
        nb_mask = obs["neighbour_mask"].reshape(B, -1)
        ob = obs["obstacles"].reshape(B, -1, obs["obstacles"].shape[-1])
        ob_mask = obs["obstacle_mask"].reshape(B, -1)

        e_s = self.self_mlp(s)  # [B, E]
        q = e_s[:, None, :]
        c_n = self.neighbour_attn(q, self.neighbour_mlp(nb), nb_mask)[:, 0]
        if ob.shape[1] > 0:
            c_o = self.obstacle_attn(q, self.obstacle_mlp(ob), ob_mask)[:, 0]
        else:
            c_o = torch.zeros_like(e_s)
        out = self.out(torch.cat([e_s, c_n, c_o], dim=-1))
        return out.reshape(*lead, -1)
