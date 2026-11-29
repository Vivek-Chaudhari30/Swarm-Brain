"""The same actor/critic weights run unchanged for different swarm sizes."""

from __future__ import annotations

import torch

from swarm_brain.algos.mappo import build_actor_critic
from swarm_brain.envs.swarm_env import SwarmEnv
from tests.conftest import make_cfg


def test_same_weights_run_at_n_4_8_32() -> None:
    cfg = make_cfg("env.num_envs=2")
    torch.manual_seed(0)
    actor, critic, _ = build_actor_critic(cfg)
    before = {k: v.clone() for k, v in actor.state_dict().items()}
    for n in (4, 8, 32):
        env = SwarmEnv(cfg, num_drones=n, seed=0)
        obs = env.reset()
        for _ in range(3):
            action, _u, logp = actor.act(obs)
            assert action.shape == (2, n, 3) and logp.shape == (2, n)
            assert torch.isfinite(action).all() and action.abs().max() <= 1.0
            with torch.no_grad():
                v = critic(obs)
            assert v.shape == (2, n) and torch.isfinite(v).all()
            obs, *_ = env.step(action)
    for k, v in actor.state_dict().items():
        assert torch.equal(v, before[k])


def test_actor_output_depends_only_on_local_view() -> None:
    """A drone far from everyone else acts identically whether the swarm has 4 or 32 members."""
    cfg = make_cfg("env.num_envs=1", "sim.comm.radius=1.0")
    torch.manual_seed(0)
    actor, _, _ = build_actor_critic(cfg)
    means = []
    for n in (4, 32):
        env = SwarmEnv(cfg, num_drones=n, seed=0)
        env.reset()
        env.sim.pos[0, 0] = torch.tensor([-4.5, -4.5, 1.0])  # isolated corner drone
        env.sim.pos[0, 1:, 0] = env.sim.pos[0, 1:, 0].clamp(min=-2.0)
        env.task.goals[0, 0] = torch.tensor([0.0, 0.0, 1.5])
        obs = env._observe()
        assert not obs["neighbour_mask"][0, 0].any()
        with torch.no_grad():
            means.append(actor(obs)[0][0, 0])
    torch.testing.assert_close(means[0], means[1])
