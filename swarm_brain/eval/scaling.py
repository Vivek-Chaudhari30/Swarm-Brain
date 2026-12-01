"""Generalization sweeps: one checkpoint (and the baselines) evaluated across swarm sizes and packet loss.

Usage:
    python -m swarm_brain.eval.scaling --checkpoint runs/<run>/checkpoints/latest.pt --task circle_swap \
        --sweep n --values 4,8,16,32,64 --num_envs 256 --log docs/experiments.md
    python -m swarm_brain.eval.scaling --checkpoint ... --sweep loss \
        --values 0,0.1,0.2,0.3,0.4,0.5 --num_drones 8

Each point runs ``evaluate`` (one episode per world, identical seed for every method at that point).
Outputs go to ``runs/sweep_<timestamp>_<name>/``: ``results.json``, ``results.md``, ``<sweep>.png``.
Extra ``key=value`` arguments are Hydra overrides applied to every eval env.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from omegaconf import DictConfig

from swarm_brain.baselines import make_baseline
from swarm_brain.eval.evaluate import ActFn, evaluate, load_actor, policy_act_fn
from swarm_brain.utils.config import load_config
from swarm_brain.utils.device import resolve_device
from swarm_brain.utils.run import git_info

REPO = Path(__file__).resolve().parents[2]
MethodFactory = Callable[[DictConfig], ActFn]

SWEEPS = {
    "n": ("num_drones", "number of drones N"),
    "loss": ("packet_loss", "per-message packet loss"),
}


def run_sweep(
    sweep: str,
    values: Sequence[float],
    methods: dict[str, MethodFactory],
    base_overrides: Sequence[str],
    num_envs: int,
    num_drones: int,
    device: torch.device,
    seed: int = 12345,
) -> list[dict[str, Any]]:
    """Evaluate every method at every sweep value.

    Args:
        sweep: ``"n"`` (swarm size) or ``"loss"`` (packet loss probability).
        values: sweep values (ints for ``n``).
        methods: ``{label: factory(cfg) -> act_fn}``; factories receive the eval config of each point.
        base_overrides: Hydra overrides for every point (must include the task).
        num_envs: worlds (episodes) per point. num_drones: N for the loss sweep.

    Returns:
        One summary row per (value, method) with ``method``, ``num_drones``, ``packet_loss`` added.
    """
    if sweep not in SWEEPS:
        raise ValueError(f"sweep must be one of {sorted(SWEEPS)}")
    rows = []
    for v in values:
        n = int(v) if sweep == "n" else num_drones
        loss = float(v) if sweep == "loss" else None
        overrides = list(base_overrides) + ([f"sim.comm.packet_loss={loss}"] if loss is not None else [])
        cfg = load_config(overrides)
        for label, factory in methods.items():
            summary, _, _ = evaluate(cfg, factory(cfg), num_envs, n, device, seed=seed)
            summary.update(
                {
                    "method": label,
                    "num_drones": n,
                    "packet_loss": float(cfg.sim.comm.packet_loss),
                    "sweep": sweep,
                }
            )
            rows.append(summary)
            print(
                f"[sweep] {sweep}={v:<5} {label:26s} success {summary['success_rate']:.3f} "
                f"collided {summary['collision_rate']:.3f} "
                f"coll/drone-min {summary['collisions_per_drone_min']:.3f} "
                f"ttg {summary['time_to_goal_mean']:.2f}s",
                flush=True,
            )
    return rows


def sweep_table(rows: list[dict[str, Any]], sweep: str) -> str:
    """Markdown table: one row per sweep value; success / collided / collisions per minute per method."""
    key = SWEEPS[sweep][0]
    methods = list(dict.fromkeys(r["method"] for r in rows))
    values = list(dict.fromkeys(r[key] for r in rows))
    head = f"| {key} | " + " | ".join(f"{m} success / collided / coll/min / ttg" for m in methods) + " |"
    lines = [head, "|" + "---|" * (len(methods) + 1)]
    for v in values:
        cells = []
        for m in methods:
            r = next(r for r in rows if r[key] == v and r["method"] == m)
            cells.append(
                f"{r['success_rate']:.3f} / {r['collision_rate']:.3f} / "
                f"{r['collisions_per_drone_min']:.3f} / "
                f"{r['time_to_goal_mean']:.1f}s"
            )
        lines.append(f"| {v:g} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def plot_sweep(
    rows: list[dict[str, Any]], sweep: str, out: Path, title: str, train_value: float | None
) -> Path:
    """Success rate and collisions per drone-minute against the sweep variable, one line per method."""
    key, xlabel = SWEEPS[sweep]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    metrics = [
        ("success_rate", "success rate"),
        ("collisions_per_drone_min", "collisions per drone-minute"),
        ("time_to_goal_mean", "time to goal [s]"),
    ]
    for ax, (m, name) in zip(axes, metrics, strict=True):
        for method in dict.fromkeys(r["method"] for r in rows):
            pts = [(r[key], r[m]) for r in rows if r["method"] == method]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=method)
        if train_value is not None:
            ax.axvline(train_value, color="k", ls=":", lw=1, label="training value")
        if sweep == "n":
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted({r[key] for r in rows}))
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel(xlabel)
        ax.set_title(name)
        ax.grid(alpha=0.3)
    axes[0].set_ylim(-0.02, 1.02)
    axes[0].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--task", default="circle_swap")
    p.add_argument("--sweep", choices=sorted(SWEEPS), required=True)
    p.add_argument("--values", required=True, help="comma list, e.g. 4,8,16,32,64 or 0,0.1,0.2")
    p.add_argument("--num_drones", type=int, default=8, help="N for the packet-loss sweep")
    p.add_argument("--num_envs", type=int, default=256)
    p.add_argument("--baselines", default="rvo,apf,boids")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--name", default="sweep")
    p.add_argument("--log", default=None)
    args, overrides = p.parse_known_args()

    device = resolve_device(args.device)
    values = [float(v) for v in args.values.split(",")]
    methods: dict[str, MethodFactory] = {}
    train_value = None
    if args.checkpoint:
        actor, train_cfg = load_actor(args.checkpoint, device)
        act = policy_act_fn(actor)
        ad = train_cfg.task.get("active_drones", None)
        trained_n = f"{ad[0]}-{ad[1]}" if ad is not None else str(train_cfg.env.num_drones)
        label = f"mappo (trained N={trained_n})"
        methods[label] = lambda cfg, act=act: act
        train_value = (
            (None if ad is not None else float(train_cfg.env.num_drones))
            if args.sweep == "n"
            else float(train_cfg.sim.comm.packet_loss)
        )
    for b in filter(None, args.baselines.split(",")):
        methods[b] = lambda cfg, b=b: make_baseline(b, cfg.sim)

    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = REPO / "runs" / f"sweep_{stamp}_{args.name}"
    base = [f"task={args.task}", *overrides]
    rows = run_sweep(args.sweep, values, methods, base, args.num_envs, args.num_drones, device, args.seed)
    table = sweep_table(rows, args.sweep)
    print(table)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(rows, indent=2))
    (out / "results.md").write_text(table + "\n")
    what = "N" if args.sweep == "n" else f"packet loss (N={args.num_drones})"
    fig = plot_sweep(
        rows, args.sweep, out / f"{args.sweep}.png", f"{args.task}: sweep over {what}", train_value
    )
    print(f"[sweep] wrote {out}")

    if args.log:
        g = git_info()
        cmd = "python -m swarm_brain.eval.scaling " + " ".join(sys.argv[1:])
        entry = (
            f"\n## {dt.date.today().isoformat()} — sweep: {args.task}, {what}\n"
            f"- Command: `{cmd}`\n"
            f"- Git: {g['commit'][:7]}{' (dirty)' if g['dirty'] == 'True' else ''}; device {device.type}; "
            f"{args.num_envs} episodes per point and method, seed {args.seed}; "
            f"outputs `{out.relative_to(REPO)}`; "
            f"plot `{fig.relative_to(REPO)}`\n"
            "- Cells: success / fraction of drones that collided / collisions per drone-minute / "
            "mean time to goal\n\n"
            f"{table}\n"
        )
        with open(args.log, "a") as f:
            f.write(entry)


if __name__ == "__main__":
    main()
