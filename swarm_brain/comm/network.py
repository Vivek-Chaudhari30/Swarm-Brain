"""Inter-drone broadcast network: comm radius, per-message packet loss, fixed latency.

Every policy step each drone broadcasts its state ``(pos, vel)``. Message ``j -> i`` is received iff both
drones are alive, ``i != j``, ``||p_i - p_j|| <= radius`` at send time, and an independent
Bernoulli(1 - packet_loss) draw succeeds. Receivers see what was sent ``latency_steps`` policy steps ago:
the sender's state and whether that message got through.

Conventions: ``received[e, i, j]`` is True if receiver ``i`` holds sender ``j``'s message.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class CommOutput:
    """What every receiver has this policy step.

    Attributes:
        pos: ``[E, N, 3]`` sender positions as broadcast ``latency_steps`` ago.
        vel: ``[E, N, 3]`` sender velocities as broadcast ``latency_steps`` ago.
        received: ``[E, N, N]`` bool, receiver i holds sender j's (delayed) message.
    """

    pos: Tensor
    vel: Tensor
    received: Tensor


class CommNetwork:
    """Ring buffer of the last ``latency_steps + 1`` broadcasts.

    Args:
        num_envs: E. num_drones: N.
        radius: communication radius, m.
        packet_loss: per-message drop probability in ``[0, 1]``.
        latency_steps: fixed delay d in whole policy steps (0 = same step).
        device: torch device.
    """

    def __init__(
        self,
        num_envs: int,
        num_drones: int,
        radius: float,
        packet_loss: float,
        latency_steps: int,
        device: torch.device,
    ) -> None:
        if not 0.0 <= packet_loss <= 1.0:
            raise ValueError("packet_loss must be in [0, 1]")
        if latency_steps < 0:
            raise ValueError("latency_steps must be >= 0")
        self.num_envs = num_envs
        self.num_drones = num_drones
        self.radius = radius
        self.packet_loss = packet_loss
        self.latency_steps = latency_steps
        self.device = device
        L = latency_steps + 1
        self._states = torch.zeros(L, num_envs, num_drones, 6, device=device)  # [L, E, N, 6]
        self._received = torch.zeros(L, num_envs, num_drones, num_drones, dtype=torch.bool, device=device)
        self._ptr = 0  # next slot to write (Python int: no device sync)
        self._eye = torch.eye(num_drones, dtype=torch.bool, device=device)

    def compute_received(self, dist: Tensor, alive: Tensor, gen: torch.Generator) -> Tensor:
        """Delivery mask for messages sent now.

        Args:
            dist: ``[E, N, N]`` pairwise distances at send time. alive: ``[E, N]`` bool.

        Returns:
            ``[E, N, N]`` bool.
        """
        ok = (dist <= self.radius) & alive[:, :, None] & alive[:, None, :] & ~self._eye
        if self.packet_loss > 0:
            u = torch.rand(dist.shape, generator=gen, device=self.device)
            ok = ok & (u >= self.packet_loss)
        return ok

    def push(self, pos: Tensor, vel: Tensor, received: Tensor) -> None:
        """Store this step's broadcast. pos, vel: ``[E, N, 3]``; received: ``[E, N, N]``."""
        self._states[self._ptr] = torch.cat([pos, vel], dim=-1)
        self._received[self._ptr] = received
        self._ptr = (self._ptr + 1) % (self.latency_steps + 1)

    def fill(self, env_mask: Tensor, pos: Tensor, vel: Tensor, received: Tensor) -> None:
        """Overwrite every buffer slot of the masked worlds with one broadcast (used on reset).

        After a reset the first ``d`` reads return the reset-time state instead of stale data from the
        previous episode.
        """
        state = torch.cat([pos, vel], dim=-1)[None]
        self._states = torch.where(env_mask[None, :, None, None], state, self._states)
        self._received = torch.where(env_mask[None, :, None, None], received[None], self._received)

    def read(self) -> CommOutput:
        """The broadcast from exactly ``latency_steps`` pushes ago."""
        slot = self._ptr  # after a push, the next slot to overwrite is the oldest (d pushes old)
        s = self._states[slot]
        return CommOutput(pos=s[..., :3], vel=s[..., 3:], received=self._received[slot])

    def peek(self, pos: Tensor, vel: Tensor, dist: Tensor, alive: Tensor, gen: torch.Generator) -> CommOutput:
        """What ``step`` would return, without mutating the buffer (used for pre-reset final observations)."""
        if self.latency_steps == 0:
            return CommOutput(pos=pos, vel=vel, received=self.compute_received(dist, alive, gen))
        slot = (self._ptr + 1) % (self.latency_steps + 1)  # oldest slot after a hypothetical push
        s = self._states[slot]
        return CommOutput(pos=s[..., :3], vel=s[..., 3:], received=self._received[slot])

    def step(
        self,
        pos: Tensor,
        vel: Tensor,
        dist: Tensor,
        alive: Tensor,
        gen: torch.Generator,
        reset_mask: Tensor | None = None,
    ) -> CommOutput:
        """Broadcast the current state and return what receivers hold now.

        Args:
            pos, vel: ``[E, N, 3]`` current state. dist: ``[E, N, N]`` current pairwise distances.
            alive: ``[E, N]`` bool. gen: generator.
            reset_mask: optional ``[E]`` bool; those worlds get their whole buffer filled with this broadcast.
        """
        received = self.compute_received(dist, alive, gen)
        self.push(pos, vel, received)
        if reset_mask is not None:
            self.fill(reset_mask, pos, vel, received)
        return self.read()
