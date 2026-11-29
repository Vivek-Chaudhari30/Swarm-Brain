"""Latency ring buffer and comm radius."""

from __future__ import annotations

import pytest
import torch

from swarm_brain.comm.network import CommNetwork
from swarm_brain.sim.collision import pairwise

CPU = torch.device("cpu")


@pytest.mark.parametrize("d", [0, 1, 3])
def test_latency_returns_states_exactly_d_steps_old(d: int) -> None:
    E, N = 2, 3
    comm = CommNetwork(E, N, radius=100.0, packet_loss=0.0, latency_steps=d, device=CPU)
    alive = torch.ones(E, N, dtype=torch.bool)
    gen = torch.Generator()
    for t in range(10):
        pos = torch.full((E, N, 3), float(t))
        vel = torch.full((E, N, 3), float(-t))
        _, dist = pairwise(pos)
        out = comm.step(
            pos, vel, dist, alive, gen, reset_mask=torch.ones(E, dtype=torch.bool) if t == 0 else None
        )
        expected = max(t - d, 0)  # before d steps have elapsed, the reset-time state is returned
        assert torch.all(out.pos == expected), (t, out.pos[0, 0, 0].item())
        assert torch.all(out.vel == -expected)


def test_latency_reset_fills_only_masked_worlds() -> None:
    comm = CommNetwork(2, 2, radius=100.0, packet_loss=0.0, latency_steps=2, device=CPU)
    alive = torch.ones(2, 2, dtype=torch.bool)
    gen = torch.Generator()
    for t in range(3):
        pos = torch.full((2, 2, 3), float(t))
        comm.step(pos, pos, pairwise(pos)[1], alive, gen)
    pos = torch.full((2, 2, 3), 7.0)
    out = comm.step(pos, pos, pairwise(pos)[1], alive, gen, reset_mask=torch.tensor([True, False]))
    assert torch.all(out.pos[0] == 7.0)  # reset world: buffer refilled with current state
    assert torch.all(out.pos[1] == 1.0)  # other world: still 2 steps old


def test_received_mask_is_delayed_too() -> None:
    comm = CommNetwork(1, 2, radius=1.0, packet_loss=0.0, latency_steps=1, device=CPU)
    alive = torch.ones(1, 2, dtype=torch.bool)
    near = torch.tensor([[[0.0, 0, 0], [0.5, 0, 0]]])
    far = torch.tensor([[[0.0, 0, 0], [5.0, 0, 0]]])
    gen = torch.Generator()
    comm.step(near, near, pairwise(near)[1], alive, gen, reset_mask=torch.ones(1, dtype=torch.bool))
    out = comm.step(far, far, pairwise(far)[1], alive, gen)
    assert out.received[0, 0, 1]  # message sent when in range is still delivered one step later
    out = comm.step(far, far, pairwise(far)[1], alive, gen)
    assert not out.received[0, 0, 1]
