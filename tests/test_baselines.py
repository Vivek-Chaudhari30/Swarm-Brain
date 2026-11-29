"""Baselines: output contract, time-to-collision, and head-on avoidance."""

from __future__ import annotations

import math

import pytest
import torch

from swarm_brain.baselines import make_baseline, wall_push
from swarm_brain.baselines.orca import time_to_collision
from swarm_brain.envs.swarm_env import SwarmEnv
from tests.conftest import make_cfg


@pytest.mark.parametrize("name", ["boids", "apf", "rvo"])
def test_output_contract(name: str) -> None:
    cfg = make_cfg(
        "env.num_envs=3",
        "env.num_drones=7",
        "sim.world.obstacles.max_count=2",
        "sim.world.obstacles.count_range=[2,2]",
    )
    env = SwarmEnv(cfg, seed=0)
    obs = env.reset()
    act = make_baseline(name, cfg.sim)(obs)
    assert act.shape == (3, 7, 3) and act.dtype == torch.float32
    assert torch.isfinite(act).all() and act.abs().max() <= 1.0


def test_time_to_collision_head_on() -> None:
    p = torch.tensor([[2.0, 0.0, 0.0]])  # other is 2 m ahead
    v = torch.tensor([[1.0, 0.0, 0.0]])  # closing at 1 m/s
    assert math.isclose(time_to_collision(p, v, 0.5).item(), 1.5, rel_tol=1e-5)
    assert math.isinf(time_to_collision(p, -v, 0.5).item())  # moving apart
    assert math.isinf(time_to_collision(p, torch.tensor([[0.0, 1.0, 0.0]]), 0.5).item())  # passes wide
    inside = torch.tensor([[0.1, 0.0, 0.0]])
    assert time_to_collision(inside, v, 0.5).item() == 0.0  # overlapping and closing
    assert math.isinf(time_to_collision(inside, -v, 0.5).item())  # overlapping but escaping


def test_wall_push_direction() -> None:
    walls = torch.tensor([[0.1, 2.0, 2.0, 2.0, 2.0, 0.1]])  # near x-min wall and the ceiling
    push = wall_push(walls, d0=0.4, gain=1.0)[0]
    assert push[0] > 0 and push[2] < 0 and push[1] == 0


@pytest.mark.parametrize("name", ["rvo", "apf"])
def test_head_on_swap_without_collision(name: str) -> None:
    cfg = make_cfg("task=circle_swap", "env.num_envs=8", "env.num_drones=2")
    env = SwarmEnv(cfg, seed=0)
    obs = env.reset()
    policy = make_baseline(name, cfg.sim)
    finished = torch.zeros(8, dtype=torch.bool)
    for _ in range(env.episode_length):
        obs, _, _, info = env.step(policy(obs))
        assert not (info["collisions"]["any"] & ~finished[:, None]).any()
        finished |= info["episode_done"]
        if finished.all():
            break
    assert finished.all()
