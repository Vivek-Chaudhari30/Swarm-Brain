"""GAE, normalizers, tanh-Gaussian log-prob, and a tiny end-to-end MAPPO/IPPO update on CPU."""

from __future__ import annotations

import pytest
import torch
from torch.distributions import Normal, TanhTransform, TransformedDistribution

from swarm_brain.algos.mappo import MAPPO, build_actor_critic
from swarm_brain.algos.normalizers import RunningMeanStd
from swarm_brain.algos.rollout_buffer import RolloutBuffer
from swarm_brain.envs.swarm_env import SwarmEnv
from tests.conftest import make_cfg

CPU = torch.device("cpu")


def test_gae_matches_hand_computation() -> None:
    T, gamma, lam = 3, 0.9, 0.8
    buf = RolloutBuffer(T, 1, 1, {"x": torch.zeros(1, 1, 1)}, 3, CPU)
    rewards, values = [1.0, 2.0, 3.0], [0.5, 1.0, 1.5]
    dones = [False, True, False]
    for t in range(T):
        f = lambda x: torch.tensor([[x]])  # noqa: E731
        buf.store(
            t, {}, torch.zeros(1, 1, 3), f(0.0), f(values[t]), f(rewards[t]), f(dones[t]).bool(), f(1).bool()
        )
    last = 2.0
    buf.compute_gae(torch.tensor([[last]]), gamma, lam)
    # manual, backwards
    d2 = 3.0 + gamma * last - 1.5
    a2 = d2
    d1 = 2.0 + 0.0 - 1.0  # done at t=1: no bootstrap
    a1 = d1
    d0 = 1.0 + gamma * 1.0 - 0.5
    a0 = d0 + gamma * lam * a1
    torch.testing.assert_close(buf.advantage.flatten(), torch.tensor([a0, a1, a2]))
    torch.testing.assert_close(buf.returns.flatten(), torch.tensor([a0 + 0.5, a1 + 1.0, a2 + 1.5]))


def test_running_mean_std_matches_batch_stats_with_mask() -> None:
    torch.manual_seed(0)
    rms = RunningMeanStd((3,), eps=1e-8)
    xs, ms = [], []
    for _ in range(4):
        x = torch.randn(50, 7, 3) * 2 + 1
        m = torch.rand(50, 7) > 0.3
        rms.update(x, m)
        xs.append(x[m])
        ms.append(m)
    allx = torch.cat(xs)
    torch.testing.assert_close(rms.mean, allx.mean(0), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(rms.var, allx.var(0, unbiased=False), atol=1e-3, rtol=1e-3)
    before = rms.mean.clone()
    rms.update(torch.randn(5, 3), torch.zeros(5, dtype=torch.bool))  # empty batch is a no-op
    torch.testing.assert_close(rms.mean, before)


def test_tanh_gaussian_log_prob_matches_torch_distributions() -> None:
    cfg = make_cfg()
    actor, _, _ = build_actor_critic(cfg)
    mean = torch.randn(5, 3)
    log_std = torch.full((3,), -0.3)
    u = torch.randn(5, 3) * 1.5
    ours = actor.log_prob(mean, log_std, u)
    ref = TransformedDistribution(Normal(mean, log_std.exp()), [TanhTransform(cache_size=1)])
    torch.testing.assert_close(ours, ref.log_prob(torch.tanh(u)).sum(-1), atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("algo", ["mappo", "ippo"])
def test_tiny_update_end_to_end(algo: str) -> None:
    cfg = make_cfg(
        f"algo={algo}",
        "env.num_envs=4",
        "env.num_drones=3",
        "algo.rollout_length=8",
        "algo.epochs=2",
        "algo.num_minibatches=2",
        "task.episode_length=5",  # forces truncation + auto-reset inside the rollout
        "policy.hidden=32",
        "policy.embed=16",
        "policy.critic_hidden=32",
        "policy.critic_layers=1",
    )
    torch.manual_seed(0)
    env = SwarmEnv(cfg, seed=0, final_obs=cfg.algo.critic == "local")
    actor, critic, normalizer = build_actor_critic(cfg)
    algo_ = MAPPO(actor, critic, normalizer, cfg.algo, 3, CPU, torch.Generator().manual_seed(0))
    a0 = {k: v.clone() for k, v in actor.state_dict().items()}
    c0 = {k: v.clone() for k, v in critic.state_dict().items()}

    obs = env.reset()
    obs, stats = algo_.collect(env, obs)
    summary = stats.summary()
    assert summary["rollout/episodes"] == 4  # one truncation per world in 8 steps with limit 5
    metrics = algo_.update()
    assert all(torch.isfinite(torch.tensor(v)) for v in metrics.values())
    assert any(not torch.equal(v, a0[k]) for k, v in actor.state_dict().items())
    assert any(not torch.equal(v, c0[k]) for k, v in critic.state_dict().items())
    assert normalizer.rms["self"].count > 1  # statistics updated after the update
    assert algo_.iteration == 1

    sd = algo_.state_dict()
    actor2, critic2, norm2 = build_actor_critic(cfg)
    algo2 = MAPPO(actor2, critic2, norm2, cfg.algo, 3, CPU, torch.Generator())
    algo2.load_state_dict(sd)
    with torch.no_grad():
        torch.testing.assert_close(actor2(obs)[0], actor(obs)[0])
