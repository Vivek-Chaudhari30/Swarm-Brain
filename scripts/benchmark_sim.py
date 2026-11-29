"""Benchmark SwarmEnv throughput with a random policy.

Example:
    python scripts/benchmark_sim.py --num_envs 2048 --num_drones 8 --steps 500 --device cuda

Prints env-steps/sec (world transitions per second, one transition = one 20 Hz policy step with 5 physics
substeps) and agent-steps/sec (env-steps x N). Any extra ``key=value`` arguments are Hydra overrides, e.g.
``sim.world.obstacles.max_count=4 sim.comm.packet_loss=0.2``.
"""

from __future__ import annotations

import argparse
import time

import torch

from swarm_brain.envs.swarm_env import SwarmEnv
from swarm_brain.utils.config import load_config
from swarm_brain.utils.device import resolve_device, synchronize


def random_rollout(env: SwarmEnv, steps: int, gen: torch.Generator) -> torch.Tensor:
    """Run ``steps`` random-policy steps; returns summed reward ``[E, N]`` (stays on device)."""
    total = torch.zeros(env.num_envs, env.num_drones, device=env.device)
    for _ in range(steps):
        actions = torch.rand(env.num_envs, env.num_drones, 3, generator=gen, device=env.device) * 2 - 1
        _, rew, _, _ = env.step(actions)
        total += rew
    return total


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--num_envs", "--num-envs", type=int, default=2048)
    p.add_argument("--num_drones", "--num-drones", type=int, default=8)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    args, overrides = p.parse_known_args()

    device = resolve_device(args.device)
    cfg = load_config(overrides)
    env = SwarmEnv(cfg, device=device, num_envs=args.num_envs, num_drones=args.num_drones, seed=args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed + 1)

    env.reset()
    random_rollout(env, args.warmup, gen)
    synchronize(device)
    t0 = time.perf_counter()
    total = random_rollout(env, args.steps, gen)
    synchronize(device)
    elapsed = time.perf_counter() - t0

    env_sps = args.num_envs * args.steps / elapsed
    print(
        f"device={device.type} E={args.num_envs} N={args.num_drones} steps={args.steps} "
        f"time={elapsed:.3f}s ({1e3 * elapsed / args.steps:.2f} ms/step)\n"
        f"  env-steps/sec:   {env_sps:,.0f}\n"
        f"  agent-steps/sec: {env_sps * args.num_drones:,.0f}\n"
        f"  physics-substeps x drones/sec: {env_sps * args.num_drones * env.sim.decimation:,.0f}\n"
        f"  (mean reward per drone-step: {total.mean().item() / args.steps:+.4f})"
    )


if __name__ == "__main__":
    main()
