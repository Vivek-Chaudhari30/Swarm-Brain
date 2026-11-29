"""Evaluate a learned policy or a baseline: every world plays exactly one episode from identical seeds."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from omegaconf import DictConfig, OmegaConf
from torch import Tensor

from swarm_brain.algos.mappo import build_actor_critic
from swarm_brain.envs.swarm_env import SwarmEnv
from swarm_brain.eval.metrics import EpisodeMetrics
from swarm_brain.policy.actor import Actor
from swarm_brain.viz.record import TrajectoryRecorder

ActFn = Callable[[dict[str, Tensor]], Tensor]


def load_actor(checkpoint: Path | str, device: torch.device) -> tuple[Actor, DictConfig]:
    """Load the actor (with its obs normalizer) and the training config from a ``train.py`` checkpoint."""
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    train_cfg = OmegaConf.create(ckpt["config"])
    actor, _, _ = build_actor_critic(train_cfg)
    actor.load_state_dict(ckpt["algo"]["actor"])
    return actor.to(device).eval(), train_cfg


def policy_act_fn(actor: Actor) -> ActFn:
    """Deterministic (mean) actions from a learned actor."""

    def act(obs: dict[str, Tensor]) -> Tensor:
        with torch.no_grad():
            return actor.act(obs, deterministic=True)[0]

    return act


@torch.no_grad()
def evaluate(
    cfg: DictConfig,
    act_fn: ActFn,
    num_envs: int,
    num_drones: int,
    device: torch.device,
    seed: int = 12345,
    record_worlds: int = 0,
) -> tuple[dict[str, float], EpisodeMetrics, TrajectoryRecorder | None]:
    """Run one episode in each of ``num_envs`` worlds and compute metrics.

    The env seed fixes spawns, goals, obstacles, comm drops and sensor noise, so every method sees the same
    first episodes. No host syncs inside the loop.

    Returns:
        ``(summary, metrics, recorder)``; ``recorder`` is None when ``record_worlds == 0``.
    """
    env = SwarmEnv(cfg, device=device, num_envs=num_envs, num_drones=num_drones, seed=seed)
    obs = env.reset()
    metrics = EpisodeMetrics(num_envs, num_drones, env.sim.policy_dt, device)
    rec = (
        TrajectoryRecorder(list(range(min(record_worlds, num_envs))), env.sim, env.task.goals)
        if record_worlds
        else None
    )
    for _ in range(env.episode_length):
        obs, _, _, info = env.step(act_fn(obs))
        fs = info["final_state"]
        metrics.update(info, fs[..., :3], info["alive"])
        if rec is not None:
            rec.update(info)
    return metrics.summary(), metrics, rec


def format_table(rows: list[dict[str, Any]]) -> str:
    """Markdown table of evaluation summaries (one row per method)."""
    cols = [
        ("method", "method", "{}"),
        ("N", "num_drones", "{}"),
        ("success", "success_rate", "{:.3f}"),
        ("reach", "reach_rate", "{:.3f}"),
        ("collided", "collision_rate", "{:.3f}"),
        ("coll/drone-min", "collisions_per_drone_min", "{:.3f}"),
        ("min sep p05 [m]", "min_sep_p05", "{:.3f}"),
        ("min sep p50 [m]", "min_sep_p50", "{:.3f}"),
        ("min sep min [m]", "min_sep_min", "{:.3f}"),
        ("time to goal [s]", "time_to_goal_mean", "{:.2f}"),
    ]
    head = "| " + " | ".join(c[0] for c in cols) + " |"
    sep = "|" + "---|" * len(cols)
    lines = [head, sep]
    for r in rows:
        lines.append("| " + " | ".join(fmt.format(r[key]) for _, key, fmt in cols) + " |")
    return "\n".join(lines)
