"""Neighbour and obstacle sensing: ordering, masks, padding, packet loss."""

from __future__ import annotations

import torch

from swarm_brain.comm.network import CommNetwork
from swarm_brain.sim.collision import pairwise
from swarm_brain.sim.sensors import knn_neighbours, knn_obstacles

CPU = torch.device("cpu")


def _line(xs: list[float]) -> tuple[torch.Tensor, torch.Tensor]:
    pos = torch.tensor([[[x, 0.0, 1.0] for x in xs]])
    vel = torch.zeros_like(pos)
    vel[0, :, 1] = torch.arange(len(xs), dtype=torch.float32)  # distinguishable velocities
    return pos, vel


def _rel(pos: torch.Tensor, vel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return pos[:, None] - pos[:, :, None], vel[:, None] - vel[:, :, None]


def test_nearest_first_and_relative_features() -> None:
    pos, vel = _line([0.0, 3.0, 1.0, 2.0])
    rel_p, rel_v = _rel(pos, vel)
    eye = torch.eye(4, dtype=torch.bool)
    sel = ~eye[None]
    feats, mask = knn_neighbours(rel_p, rel_v, sel, sel, k=2)
    assert mask[0, 0].all()
    torch.testing.assert_close(feats[0, 0, :, 0], torch.tensor([1.0, 2.0]))  # drones 2 then 3
    torch.testing.assert_close(feats[0, 0, :, 4], torch.tensor([2.0, 3.0]))  # their relative y-velocity


def test_out_of_range_masked_via_comm_radius() -> None:
    pos, vel = _line([0.0, 1.0, 5.0])
    comm = CommNetwork(1, 3, radius=2.0, packet_loss=0.0, latency_steps=0, device=CPU)
    _, dist = pairwise(pos)
    out = comm.step(pos, vel, dist, torch.ones(1, 3, dtype=torch.bool), torch.Generator())
    rel_p, rel_v = _rel(out.pos, out.vel)
    # brief-style selection: rank all others, then mask by reception
    sel = ~torch.eye(3, dtype=torch.bool)[None]
    feats, mask = knn_neighbours(rel_p, rel_v, sel, out.received, k=2)
    assert mask[0, 0].tolist() == [True, False]  # drone 1 in range, drone 2 (5 m) out of range
    assert torch.all(feats[0, 0, 1] == 0)
    assert mask[0, 2].tolist() == [False, False]  # drone 2 hears nobody


def test_dropped_packets_masked_and_replaced_when_selecting_among_received() -> None:
    pos, vel = _line([0.0, 0.5, 1.0, 1.5])
    rel_p, rel_v = _rel(pos, vel)
    received = ~torch.eye(4, dtype=torch.bool)[None]
    received[0, 0, 1] = False  # drone 0 dropped drone 1's packet
    sel_all = ~torch.eye(4, dtype=torch.bool)[None]

    # mask-after-topk: slot of drone 1 is invalid
    _, mask = knn_neighbours(rel_p, rel_v, sel_all, received, k=2)
    assert mask[0, 0].tolist() == [False, True]
    # select-among-received (default, architecture.md §10.3): next-nearest heard drones fill in
    feats, mask = knn_neighbours(rel_p, rel_v, received, received, k=2)
    assert mask[0, 0].tolist() == [True, True]
    torch.testing.assert_close(feats[0, 0, :, 0], torch.tensor([1.0, 1.5]))


def test_full_packet_loss_masks_everything() -> None:
    pos, vel = _line([0.0, 0.5, 1.0])
    comm = CommNetwork(1, 3, radius=10.0, packet_loss=1.0, latency_steps=0, device=CPU)
    _, dist = pairwise(pos)
    out = comm.step(pos, vel, dist, torch.ones(1, 3, dtype=torch.bool), torch.Generator())
    assert not out.received.any()


def test_packet_loss_rate_statistics() -> None:
    E, N = 200, 8
    pos = torch.zeros(E, N, 3)
    comm = CommNetwork(E, N, radius=1.0, packet_loss=0.3, latency_steps=0, device=CPU)
    _, dist = pairwise(pos)
    out = comm.step(pos, pos, dist, torch.ones(E, N, dtype=torch.bool), torch.Generator().manual_seed(0))
    rate = out.received.float().sum() / (E * N * (N - 1))
    assert abs(rate.item() - 0.7) < 0.02


def test_padding_when_fewer_neighbours_than_k() -> None:
    pos, vel = _line([0.0, 1.0, 2.0])  # N - 1 = 2 < K = 5
    rel_p, rel_v = _rel(pos, vel)
    sel = ~torch.eye(3, dtype=torch.bool)[None]
    feats, mask = knn_neighbours(rel_p, rel_v, sel, sel, k=5)
    assert feats.shape == (1, 3, 5, 6) and mask.shape == (1, 3, 5)
    assert mask[0].sum(-1).tolist() == [2, 2, 2]
    assert torch.all(feats[0, :, 2:] == 0)


def test_single_drone_has_no_neighbours() -> None:
    pos, vel = _line([0.0])
    rel_p, rel_v = _rel(pos, vel)
    sel = torch.zeros(1, 1, 1, dtype=torch.bool)
    feats, mask = knn_neighbours(rel_p, rel_v, sel, sel, k=3)
    assert feats.shape == (1, 1, 3, 6) and not mask.any()


def test_dead_drones_excluded() -> None:
    pos, vel = _line([0.0, 0.5, 1.0])
    alive = torch.tensor([[True, False, True]])
    comm = CommNetwork(1, 3, radius=10.0, packet_loss=0.0, latency_steps=0, device=CPU)
    _, dist = pairwise(pos)
    out = comm.step(pos, vel, dist, alive, torch.Generator())
    assert out.received[0, 0].tolist() == [False, False, True]


def test_obstacles_nearest_by_surface_and_padding() -> None:
    pos = torch.tensor([[[0.0, 0.0, 1.0]]])
    obstacles = torch.tensor([[[2.0, 0.0, 0.1], [0.0, 2.5, 1.0], [9.0, 9.0, 0.2]]])  # surface 1.9, 1.5, ...
    omask = torch.tensor([[True, True, False]])
    feats, mask = knn_obstacles(pos, obstacles, omask, m=4)
    assert feats.shape == (1, 1, 4, 3)
    assert mask[0, 0].tolist() == [True, True, False, False]
    torch.testing.assert_close(feats[0, 0, 0], torch.tensor([0.0, 2.5, 1.0]))
    torch.testing.assert_close(feats[0, 0, 1], torch.tensor([2.0, 0.0, 0.1]))
    assert torch.all(feats[0, 0, 2:] == 0)


def test_no_obstacle_slots() -> None:
    feats, mask = knn_obstacles(
        torch.zeros(2, 3, 3), torch.zeros(2, 0, 3), torch.zeros(2, 0, dtype=torch.bool), 4
    )
    assert feats.shape == (2, 3, 4, 3) and not mask.any()
