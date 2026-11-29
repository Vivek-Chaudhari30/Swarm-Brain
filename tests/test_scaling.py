"""Sweep plumbing for the generalization evals (tiny sizes, CPU)."""

from __future__ import annotations

from pathlib import Path

import torch

from swarm_brain.baselines import make_baseline
from swarm_brain.eval.scaling import plot_sweep, run_sweep, sweep_table

CPU = torch.device("cpu")
BASE = ["task=circle_swap", "task.episode_length=10"]


def _hover(cfg):
    return lambda obs: torch.zeros((*obs["self"].shape[:-1], 3))


def test_n_sweep_rows_and_plot(tmp_path: Path) -> None:
    methods = {"hover": _hover, "apf": lambda cfg: make_baseline("apf", cfg.sim)}
    rows = run_sweep("n", [2, 4, 16], methods, BASE, num_envs=2, num_drones=8, device=CPU)
    assert [(r["num_drones"], r["method"]) for r in rows] == [
        (2, "hover"),
        (2, "apf"),
        (4, "hover"),
        (4, "apf"),
        (16, "hover"),
        (16, "apf"),
    ]
    assert all(r["all_finished"] == 1.0 for r in rows)
    table = sweep_table(rows, "n")
    assert table.count("\n") == 4 and "| 16 |" in table
    assert plot_sweep(rows, "n", tmp_path / "n.png", "t", 8).stat().st_size > 0


def test_loss_sweep_sets_packet_loss() -> None:
    rows = run_sweep("loss", [0.0, 0.5], {"hover": _hover}, BASE, num_envs=2, num_drones=3, device=CPU)
    assert [r["packet_loss"] for r in rows] == [0.0, 0.5]
    assert all(r["num_drones"] == 3 for r in rows)
