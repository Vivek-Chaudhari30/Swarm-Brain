"""On-device rollout storage ``[T, E, N, ...]`` and GAE with per-drone termination and alive masks."""

from __future__ import annotations

import torch
from torch import Tensor


class RolloutBuffer:
    """Preallocated rollout storage.

    Per step ``t`` it holds the observation the action was taken from, the pre-squash action ``u``, its
    log-prob, the (denormalized) value estimate, the reward, the per-drone ``done`` flag (world ended or
    drone died during the step), and ``alive`` (drone alive at the start of the step; dead drones' samples
    are excluded from every loss and statistic).

    Args:
        T, E, N: rollout length, worlds, drones.
        obs_example: one observation dict ``{key: [E, N, ...]}`` used to allocate storage.
        action_dim: 3.
        device: torch device.
    """

    def __init__(
        self, T: int, E: int, N: int, obs_example: dict[str, Tensor], action_dim: int, device: torch.device
    ) -> None:
        self.T, self.E, self.N = T, E, N
        self.obs = {k: torch.zeros(T, *v.shape, dtype=v.dtype, device=device) for k, v in obs_example.items()}
        self.u = torch.zeros(T, E, N, action_dim, device=device)
        self.log_prob = torch.zeros(T, E, N, device=device)
        self.value = torch.zeros(T, E, N, device=device)
        self.reward = torch.zeros(T, E, N, device=device)
        self.done = torch.zeros(T, E, N, dtype=torch.bool, device=device)
        self.alive = torch.zeros(T, E, N, dtype=torch.bool, device=device)
        self.advantage = torch.zeros(T, E, N, device=device)
        self.returns = torch.zeros(T, E, N, device=device)

    def store(
        self,
        t: int,
        obs: dict[str, Tensor],
        u: Tensor,
        log_prob: Tensor,
        value: Tensor,
        reward: Tensor,
        done: Tensor,
        alive: Tensor,
    ) -> None:
        """Write step ``t``. Shapes: obs fields ``[E, N, ...]``, u ``[E, N, A]``, others ``[E, N]``."""
        for k, v in obs.items():
            if k in self.obs:
                self.obs[k][t] = v
        self.u[t] = u
        self.log_prob[t] = log_prob
        self.value[t] = value
        self.reward[t] = reward
        self.done[t] = done
        self.alive[t] = alive

    @torch.no_grad()
    def compute_gae(self, last_value: Tensor, gamma: float, lam: float) -> None:
        """Generalized advantage estimation, written to ``advantage`` and ``returns`` ``[T, E, N]``.

        ``delta_t = r_t + gamma * V_{t+1} * (1 - done_t) - V_t``,
        ``A_t = delta_t + gamma * lam * (1 - done_t) * A_{t+1}``.
        Time-limit truncation is handled by the caller adding ``gamma * V(s_final)`` to the last reward, so
        ``done`` here always means "no bootstrap". Values of dead drones are zeroed.

        Args:
            last_value: ``[E, N]`` denormalized value of the observation after the last step.
        """
        not_done = (~self.done).float()
        value = self.value * self.alive.float()
        next_adv = torch.zeros_like(last_value)
        next_value = last_value
        for t in reversed(range(self.T)):
            delta = self.reward[t] + gamma * next_value * not_done[t] - value[t]
            next_adv = delta + gamma * lam * not_done[t] * next_adv
            self.advantage[t] = next_adv
            next_value = value[t]
        self.returns = self.advantage + value
