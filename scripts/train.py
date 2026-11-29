"""Train MAPPO (default) or IPPO (``algo=ippo``) on a swarm task.

Examples:
    python scripts/train.py name=gr_cpu device=cpu env.num_envs=64 env.num_drones=4 algo.total_agent_steps=2e6
    python scripts/train.py name=gr_a6000 device=cuda            # E=2048, N=8 defaults

Outputs go to ``runs/<timestamp>_<name>/``: resolved ``config.yaml``, ``git.txt``, TensorBoard events,
``checkpoints/``. Scalars are logged against ``global_step`` = total agent-steps (env-steps x N).
"""

from __future__ import annotations

import time
from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from swarm_brain.algos.mappo import MAPPO, build_actor_critic
from swarm_brain.envs.swarm_env import SwarmEnv
from swarm_brain.utils.device import resolve_device
from swarm_brain.utils.run import MetricLogger, save_run_metadata
from swarm_brain.utils.seeding import make_generator, seed_everything


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    run_dir = Path(HydraConfig.get().runtime.output_dir)
    save_run_metadata(run_dir, cfg)
    seed_everything(int(cfg.seed))
    device = resolve_device(str(cfg.device))

    env = SwarmEnv(cfg, device=device, final_obs=cfg.algo.critic == "local")
    actor, critic, normalizer = build_actor_critic(cfg)
    E, N, T = env.num_envs, env.num_drones, int(cfg.algo.rollout_length)
    agent_steps_per_iter = T * E * N
    num_iters = max(int(float(cfg.algo.total_agent_steps)) // agent_steps_per_iter, 1)
    algo = MAPPO(
        actor, critic, normalizer, cfg.algo, num_iters, device, make_generator(int(cfg.seed) + 1, device)
    )
    logger = MetricLogger(run_dir, cfg)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(exist_ok=True)
    n_actor = sum(p.numel() for p in actor.parameters())
    n_critic = sum(p.numel() for p in critic.parameters())
    print(
        f"[train] run_dir={run_dir} device={device} E={E} N={N} T={T} iters={num_iters} "
        f"actor_params={n_actor:,} critic_params={n_critic:,} critic={cfg.algo.critic}",
        flush=True,
    )

    obs = env.reset()
    t_start = time.perf_counter()
    for it in range(1, num_iters + 1):
        t0 = time.perf_counter()
        obs, stats = algo.collect(env, obs)
        t1 = time.perf_counter()
        metrics = algo.update()
        t2 = time.perf_counter()
        metrics.update(stats.summary())
        step = it * agent_steps_per_iter
        metrics["perf/agent_steps_per_sec"] = agent_steps_per_iter / (t2 - t0)
        metrics["perf/rollout_sec"] = t1 - t0
        metrics["perf/update_sec"] = t2 - t1
        if it % int(cfg.logging.log_interval) == 0 or it == num_iters:
            logger.log(metrics, step)
            ret = metrics.get("episode/return", float("nan"))
            succ = metrics.get("episode/success_rate", float("nan"))
            print(
                f"[train] it {it:5d}/{num_iters} steps {step:>11,} "
                f"r/step {metrics['rollout/reward_per_drone_step']:+.4f} ep_ret {ret:8.3f} succ {succ:5.2f} "
                f"coll {metrics.get('episode/collision_rate', float('nan')):5.2f} "
                f"vloss {metrics['loss/value']:.3f} kl {metrics['train/approx_kl']:.4f} "
                f"std {metrics['train/action_std']:.3f} sps {metrics['perf/agent_steps_per_sec']:,.0f}",
                flush=True,
            )
        if it % int(cfg.logging.checkpoint_interval) == 0 or it == num_iters:
            torch.save(
                {
                    "algo": algo.state_dict(),
                    "config": OmegaConf.to_container(cfg, resolve=True),
                    "step": step,
                },
                ckpt_dir / "latest.pt",
            )
    logger.close()
    print(f"[train] done in {time.perf_counter() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
