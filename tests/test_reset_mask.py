"""reset(env_mask) touches only masked worlds."""

from __future__ import annotations

import torch

from tests.conftest import make_sim


def test_reset_mask_leaves_other_worlds_untouched() -> None:
    sim = make_sim(
        6,
        5,
        "sim.world.obstacles.max_count=3",
        "sim.world.obstacles.count_range=[1,3]",
        "sim.world.wind.enabled=true",
        "sim.collision.terminate=none",
    )
    sim.reset(sim.all_envs())
    gen = torch.Generator().manual_seed(1)
    for _ in range(20):
        sim.step(torch.rand(6, 5, 3, generator=gen) * 2 - 1)
    sim.alive[1, 2] = False  # make "alive" distinguishable too

    before = {
        "pos": sim.pos.clone(),
        "vel": sim.vel.clone(),
        "alive": sim.alive.clone(),
        "obstacles": sim.world.obstacles.clone(),
        "obstacle_mask": sim.world.obstacle_mask.clone(),
        "wind": sim.world.wind.clone(),
    }
    mask = torch.tensor([True, False, True, False, False, True])
    sim.reset(mask)
    after = {
        "pos": sim.pos,
        "vel": sim.vel,
        "alive": sim.alive,
        "obstacles": sim.world.obstacles,
        "obstacle_mask": sim.world.obstacle_mask,
        "wind": sim.world.wind,
    }
    for k in before:
        assert torch.equal(after[k][~mask], before[k][~mask]), k
    assert not torch.equal(sim.pos[mask], before["pos"][mask])
    assert torch.all(sim.vel[mask] == 0)
    assert torch.all(sim.alive[mask])
    assert torch.all(sim.world.wind[mask] == 0)  # mu = 0


def test_reset_spawns_collision_free() -> None:
    sim = make_sim(
        64,
        8,
        "sim.world.obstacles.max_count=4",
        "sim.world.obstacles.count_range=[4,4]",
        "sim.world.wind.enabled=false",
    )
    sim.reset(sim.all_envs())
    assert not sim.detect().any.any()
