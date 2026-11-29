"""Permutation invariance / equivariance of the actor and centralized critic."""

from __future__ import annotations

import torch

from swarm_brain.algos.mappo import build_actor_critic
from swarm_brain.envs.swarm_env import SwarmEnv
from tests.conftest import make_cfg


def _setup():
    cfg = make_cfg(
        "env.num_envs=3",
        "env.num_drones=6",
        "sim.world.obstacles.max_count=3",
        "sim.world.obstacles.count_range=[2,3]",
        "sim.comm.radius=4.0",
    )
    torch.manual_seed(0)
    env = SwarmEnv(cfg, seed=0)
    actor, critic, normalizer = build_actor_critic(cfg)
    obs = env.reset()
    gen = torch.Generator().manual_seed(0)
    for _ in range(5):  # non-trivial velocities and previous actions
        obs, *_ = env.step(torch.rand(3, 6, 3, generator=gen) * 2 - 1)
    normalizer.update(obs)  # non-trivial normalization statistics
    return env, actor, critic, obs


def test_shuffling_drones_shuffles_actor_outputs_identically() -> None:
    env, actor, critic, obs = _setup()
    with torch.no_grad():
        mean, _ = actor(obs)
        value = critic(obs)
    perm = torch.tensor([3, 0, 5, 1, 4, 2])
    s, task = env.sim, env.task
    s.pos, s.vel, s.alive = s.pos[:, perm], s.vel[:, perm], s.alive[:, perm]
    task.goals = task.goals[:, perm]
    env.prev_actions = env.prev_actions[:, perm]
    obs_p = env._observe()
    with torch.no_grad():
        mean_p, _ = actor(obs_p)
        value_p = critic(obs_p)
    torch.testing.assert_close(mean_p, mean[:, perm], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(value_p, value[:, perm], atol=1e-5, rtol=1e-5)


def test_neighbour_and_obstacle_slot_order_is_irrelevant() -> None:
    _, actor, _, obs = _setup()
    with torch.no_grad():
        mean, _ = actor(obs)
        shuffled = dict(obs)
        pk = torch.randperm(obs["neighbours"].shape[2], generator=torch.Generator().manual_seed(1))
        pm = torch.randperm(obs["obstacles"].shape[2], generator=torch.Generator().manual_seed(2))
        shuffled["neighbours"] = obs["neighbours"][:, :, pk]
        shuffled["neighbour_mask"] = obs["neighbour_mask"][:, :, pk]
        shuffled["obstacles"] = obs["obstacles"][:, :, pm]
        shuffled["obstacle_mask"] = obs["obstacle_mask"][:, :, pm]
        mean_s, _ = actor(shuffled)
    assert obs["neighbour_mask"].any() and obs["obstacle_mask"].any()
    torch.testing.assert_close(mean_s, mean, atol=1e-5, rtol=1e-5)


def test_padded_slots_do_not_affect_output() -> None:
    _, actor, _, obs = _setup()
    with torch.no_grad():
        mean, _ = actor(obs)
        junk = dict(obs)
        junk["neighbours"] = torch.where(obs["neighbour_mask"][..., None], obs["neighbours"], 123.0)
        mean_j, _ = actor(junk)
    torch.testing.assert_close(mean_j, mean, atol=1e-5, rtol=1e-5)
