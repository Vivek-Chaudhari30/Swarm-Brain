"""SwarmEnv API: shapes, dtypes, auto-reset, determinism."""

from __future__ import annotations

import torch

from swarm_brain.envs.swarm_env import NEIGHBOUR_DIM, OBSTACLE_DIM, SELF_DIM, STATE_DIM, SwarmEnv
from tests.conftest import make_cfg

E, N = 4, 5


def _env(seed: int = 0, *overrides: str) -> SwarmEnv:
    cfg = make_cfg(
        f"env.num_envs={E}",
        f"env.num_drones={N}",
        "sim.world.obstacles.max_count=3",
        "sim.world.obstacles.count_range=[1,3]",
        "sim.comm.packet_loss=0.2",
        "sim.comm.latency_steps=1",
        "sim.sensors.noise_std.neighbour_pos=0.01",
        *overrides,
    )
    return SwarmEnv(cfg, device="cpu", seed=seed)


def _rand_actions(gen: torch.Generator) -> torch.Tensor:
    return torch.rand(E, N, 3, generator=gen) * 2 - 1


def test_shapes_and_dtypes() -> None:
    env = _env()
    obs = env.reset()
    K, M = env.k, env.m
    expected = {
        "self": ((E, N, SELF_DIM), torch.float32),
        "neighbours": ((E, N, K, NEIGHBOUR_DIM), torch.float32),
        "neighbour_mask": ((E, N, K), torch.bool),
        "obstacles": ((E, N, M, OBSTACLE_DIM), torch.float32),
        "obstacle_mask": ((E, N, M), torch.bool),
        "alive": ((E, N), torch.bool),
        "state": ((E, N, STATE_DIM), torch.float32),
    }
    for _ in range(2):
        for k, (shape, dtype) in expected.items():
            assert obs[k].shape == shape, k
            assert obs[k].dtype == dtype, k
        obs, rew, dones, info = env.step(_rand_actions(torch.Generator().manual_seed(0)))
        assert rew.shape == (E, N) and rew.dtype == torch.float32
        assert dones.shape == (E, N) and dones.dtype == torch.bool
        assert info["final_state"].shape == (E, N, STATE_DIM)
        for v in (*info["collisions"].values(), info["alive"], info["died"]):
            assert v.shape == (E, N) and v.dtype == torch.bool
        for v in (info["terminated"], info["truncated"], info["episode_done"]):
            assert v.shape == (E,) and v.dtype == torch.bool


def test_random_rollout_auto_resets_and_stays_finite() -> None:
    env = _env(0, "task.episode_length=10")
    env.reset()
    gen = torch.Generator().manual_seed(0)
    done_count = torch.zeros(E, dtype=torch.long)
    for _ in range(35):
        obs, rew, _dones, info = env.step(_rand_actions(gen))
        done_count += info["episode_done"].long()
        assert torch.all(env.t <= 10)
        for v in obs.values():
            if v.dtype == torch.float32:
                assert torch.isfinite(v).all()
        assert torch.isfinite(rew).all()
        # rows of reset worlds start fresh: all alive, zero previous action
        r = info["episode_done"]
        assert torch.all(obs["alive"][r]) and torch.all(obs["self"][r][..., -3:] == 0)
    assert torch.all(done_count >= 3)  # every world finished at least 3 episodes (time limit 10)


def test_truncation_flags_and_final_state() -> None:
    env = _env(0, "task.episode_length=3", "sim.collision.terminate=none")
    env.reset()
    gen = torch.Generator().manual_seed(0)
    for _t in range(3):
        _, _, dones, info = env.step(_rand_actions(gen) * 0)
    assert torch.all(info["truncated"]) and not info["terminated"].any()
    assert torch.all(dones)
    assert torch.all(info["episode_length"] == 3)
    assert torch.all(env.t == 0)


def test_collision_kills_drone_and_dones_it() -> None:
    env = _env(0, "sim.world.obstacles.max_count=0", "sim.world.obstacles.count_range=[0,0]")
    env.reset()
    a = torch.zeros(E, N, 3)
    a[0, 0, 2] = -1.0  # drone (0, 0) dives into the ground
    for _ in range(60):
        _, rew, dones, info = env.step(a)
        if info["died"][0, 0]:
            break
    assert info["died"][0, 0] and dones[0, 0] and info["collisions"]["ground"][0, 0]
    assert rew[0, 0] < -5  # collision penalty
    assert not env.sim.alive[0, 0]
    _, rew, _, info = env.step(a)
    assert rew[0, 0] == 0 and not info["alive"][0, 0]


def test_determinism_under_fixed_seed() -> None:
    def rollout(seed: int) -> list[torch.Tensor]:
        env = _env(seed, "task.episode_length=8", "sim.world.wind.enabled=true")
        out = [env.reset()["self"]]
        gen = torch.Generator().manual_seed(123)
        for _ in range(20):
            obs, rew, dones, _ = env.step(_rand_actions(gen))
            out += [obs["self"], obs["neighbours"], obs["neighbour_mask"].float(), rew, dones.float()]
        return out

    a, b, c = rollout(7), rollout(7), rollout(8)
    assert all(torch.equal(x, y) for x, y in zip(a, b, strict=True))
    assert not all(torch.equal(x, y) for x, y in zip(a, c, strict=True))


def test_variable_num_drones_same_config() -> None:
    cfg = make_cfg("env.num_envs=2")
    for n in (1, 4, 8, 32):
        env = SwarmEnv(cfg, num_drones=n)
        obs = env.reset()
        obs, *_ = env.step(torch.zeros(2, n, 3))
        assert obs["neighbours"].shape == (2, n, env.k, NEIGHBOUR_DIM)
