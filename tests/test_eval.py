"""Evaluation metrics, recording, rendering, checkpoint loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from swarm_brain.algos.mappo import MAPPO, build_actor_critic
from swarm_brain.eval.evaluate import evaluate, format_table, load_actor, policy_act_fn
from swarm_brain.viz.record import npz_to_json
from swarm_brain.viz.render_mp4 import render_world
from tests.conftest import make_cfg

CPU = torch.device("cpu")


def test_hover_policy_metrics() -> None:
    cfg = make_cfg("task=circle_swap", "task.episode_length=20")
    s, metrics, _ = evaluate(cfg, lambda o: torch.zeros((*o["self"].shape[:-1], 3)), 4, 6, CPU, seed=0)
    assert s["all_finished"] == 1.0
    assert s["success_rate"] == 0.0 and s["reach_rate"] == 0.0
    assert s["collision_rate"] == 0.0 and s["collisions_per_drone_min"] == 0.0
    assert s["min_sep_min"] >= 0.3 - 1e-3  # hovering drones keep their spawn spacing
    assert s["episode_seconds_mean"] == 1.0  # 20 steps * 0.05 s
    assert metrics.min_sep_samples().numel() == 24


def test_dive_policy_counts_one_collision_per_drone() -> None:
    cfg = make_cfg("task=circle_swap", "task.episode_length=200")

    def dive(obs):
        a = torch.zeros((*obs["self"].shape[:-1], 3))
        a[..., 2] = -1.0
        return a

    s, metrics, _ = evaluate(cfg, dive, 3, 4, CPU, seed=0)
    assert s["collision_rate"] == 1.0 and s["success_rate"] == 0.0
    assert metrics.events.sum().item() == 12  # each drone dies on its first ground contact
    minutes = metrics.alive_steps.sum().item() * 0.05 / 60
    assert abs(s["collisions_per_drone_min"] - 12 / minutes) < 1e-3
    assert "| method |" in format_table([{**s, "method": "dive", "num_drones": 4}])


def test_recording_json_and_mp4(tmp_path: Path) -> None:
    cfg = make_cfg("task=circle_swap", "task.episode_length=6")
    _, _, rec = evaluate(cfg, lambda o: torch.zeros((*o["self"].shape[:-1], 3)), 3, 4, CPU, record_worlds=2)
    assert rec is not None
    npz = rec.save_npz(tmp_path / "r.npz", label="test")
    d = np.load(npz)
    assert d["pos"].shape == (2, 7, 4, 3) and d["length"].tolist() == [6, 6]
    js = npz_to_json(npz, tmp_path / "r.json")
    import json

    data = json.loads(js.read_text())
    assert len(data["worlds"]) == 2 and len(data["worlds"][0]["pos"]) == 7
    mp4 = render_world(npz, tmp_path / "r.mp4", fps=10)
    assert mp4.stat().st_size > 1000


def test_load_actor_roundtrip(tmp_path: Path) -> None:
    cfg = make_cfg("env.num_envs=2", "env.num_drones=3", "policy.hidden=32", "policy.embed=16")
    actor, critic, norm = build_actor_critic(cfg)
    algo = MAPPO(actor, critic, norm, cfg.algo, 1, CPU, torch.Generator())
    from omegaconf import OmegaConf

    torch.save(
        {"algo": algo.state_dict(), "config": OmegaConf.to_container(cfg, resolve=True)}, tmp_path / "c.pt"
    )
    loaded, train_cfg = load_actor(tmp_path / "c.pt", CPU)
    assert train_cfg.policy.hidden == 32
    s, _, _ = evaluate(make_cfg("task.episode_length=5"), policy_act_fn(loaded), 2, 3, CPU)
    assert s["all_finished"] == 1.0
