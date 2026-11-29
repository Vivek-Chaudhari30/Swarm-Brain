"""circle_swap geometry."""

from __future__ import annotations

import math

import pytest
import torch

from swarm_brain.envs.swarm_env import SwarmEnv
from tests.conftest import make_cfg


@pytest.mark.parametrize("n", [2, 8, 64])
def test_spawn_on_circle_and_antipodal_goals(n: int) -> None:
    env = SwarmEnv(make_cfg("task=circle_swap", "env.num_envs=16"), num_drones=n, seed=3)
    env.reset()
    pos, goals = env.sim.pos, env.task.goals
    r = pos[..., :2].norm(dim=-1)  # arena centred at the origin
    torch.testing.assert_close(r, r[:, :1].expand_as(r), atol=1e-4, rtol=0)  # one radius per world
    torch.testing.assert_close(goals[..., :2], -pos[..., :2], atol=1e-5, rtol=0)  # antipodal
    torch.testing.assert_close(goals[..., 2], pos[..., 2])
    assert torch.all(pos[..., 2] >= 0.8) and torch.all(pos[..., 2] <= 1.6)
    r_min_n = 0.3 / (2 * math.sin(math.pi / n))
    assert torch.all(r >= max(1.0, r_min_n) - 1e-4) and torch.all(r <= max(3.0, r_min_n) + 1e-4)
    # neighbouring spawn points are at least spawn_min_separation apart
    d = torch.cdist(pos, pos) + torch.eye(n) * 99
    assert d.min() >= 0.3 - 1e-4


def test_circle_too_large_for_arena_raises() -> None:
    cfg = make_cfg("task=circle_swap", "sim.world.bounds_min=[-1,-1,0]", "sim.world.bounds_max=[1,1,3]")
    with pytest.raises(ValueError, match="circle"):
        SwarmEnv(cfg, num_envs=2, num_drones=64)


def test_reset_only_changes_masked_worlds_goals() -> None:
    env = SwarmEnv(make_cfg("task=circle_swap", "env.num_envs=4", "env.num_drones=6"), seed=0)
    env.reset()
    goals = env.task.goals.clone()
    mask = torch.tensor([True, False, False, True])
    env.sim.reset(mask, init_pos=env.task.spawn)
    env.task.reset(env.sim, mask)
    assert torch.equal(env.task.goals[~mask], goals[~mask])
    assert not torch.equal(env.task.goals[mask], goals[mask])
