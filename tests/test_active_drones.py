"""Variable swarm size via per-world active drone counts (randomized-N training)."""

from __future__ import annotations

import math

import pytest
import torch

from swarm_brain.envs.swarm_env import SwarmEnv
from tests.conftest import make_cfg


def _env(task: str = "circle_swap", lo: int = 3, hi: int = 12, E: int = 16, N: int = 12) -> SwarmEnv:
    cfg = make_cfg(f"task={task}", f"task.active_drones=[{lo},{hi}]", "task.episode_length=20")
    return SwarmEnv(cfg, num_envs=E, num_drones=N, seed=0)


def test_default_is_all_active() -> None:
    env = SwarmEnv(make_cfg("task=circle_swap"), num_envs=3, num_drones=5)
    env.reset()
    assert env.sim.alive.all() and env.task.active_mask(env.sim).all()


@pytest.mark.parametrize("task", ["circle_swap", "goal_reach"])
def test_counts_in_range_and_prefix_slots(task: str) -> None:
    env = _env(task)
    env.reset()
    alive = env.sim.alive
    counts = alive.sum(-1)
    assert counts.min() >= 3 and counts.max() <= 12 and len(set(counts.tolist())) > 1
    # active slots are a prefix 0..n-1
    idx = torch.arange(12)[None, :]
    assert torch.equal(alive, idx < counts[:, None])


def test_inactive_slots_invisible_and_unrewarded() -> None:
    env = _env()
    obs = env.reset()
    alive = env.sim.alive
    assert not obs["neighbour_mask"][~alive].any()  # inactive drones hear nothing
    # nobody hears an inactive drone: number of valid neighbours <= active count - 1
    assert torch.all(obs["neighbour_mask"].sum(-1) <= (alive.sum(-1, keepdim=True) - 1))
    for _ in range(5):
        obs, rew, _, info = env.step(torch.rand(16, 12, 3) * 2 - 1)
        assert torch.all(rew[~info["alive"]] == 0)
        assert not info["collisions"]["any"][~info["alive"]].any()


def test_circle_spacing_uses_active_count() -> None:
    env = _env(lo=4, hi=12)
    env.reset()
    for e in range(16):
        n = int(env.sim.alive[e].sum())
        p = env.sim.pos[e, :n]
        ang = torch.atan2(p[:, 1], p[:, 0])
        gaps = torch.diff(torch.sort(ang).values)
        torch.testing.assert_close(gaps, torch.full_like(gaps, 2 * math.pi / n), atol=1e-4, rtol=0)
        torch.testing.assert_close(env.task.goals[e, :n, :2], -p[:, :2], atol=1e-5, rtol=0)


def test_episode_stats_over_active_drones_only() -> None:
    env = _env(lo=4, hi=4, E=2, N=8)
    env.reset()
    env.task.reached[:, :4] = True  # all active drones reached
    _, _, _, info = env.step(torch.zeros(2, 8, 3))
    assert torch.allclose(info["episode_success"], torch.ones(2))
    assert torch.all(info["terminated"])  # every active drone reached; inactive count as done


def test_reset_keeps_other_worlds_active_mask() -> None:
    env = _env()
    env.reset()
    before = env.sim.alive.clone()
    mask = torch.zeros(16, dtype=torch.bool)
    mask[3] = True
    env._reset_worlds(mask)
    assert torch.equal(env.sim.alive[~mask], before[~mask])


def test_invalid_range_raises() -> None:
    with pytest.raises(ValueError, match="active_drones"):
        _env(lo=2, hi=20, N=8)
