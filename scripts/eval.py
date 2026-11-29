"""Evaluate a trained policy and classical baselines on identical episodes; write a results table.

Example:
    python scripts/eval.py --checkpoint runs/<run>/checkpoints/latest.pt --task circle_swap --num_drones 8 \
        --num_envs 256 --baselines rvo,apf,boids --record 3 --video --log docs/experiments.md

Every method plays one episode in each of ``--num_envs`` worlds generated from the same seed, so spawns,
goals, obstacles, packet drops and sensor noise are identical across methods. Outputs go to
``runs/eval_<timestamp>_<name>/``: ``results.json``, ``results.md``, ``min_sep_hist.png``, recordings
(``.npz`` + replay-viewer ``.json``) and optional MP4s. With ``--log`` the table is appended to that file.
Extra ``key=value`` arguments are Hydra overrides applied to the eval env (e.g. ``sim.comm.packet_loss=0.2``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from swarm_brain.baselines import make_baseline
from swarm_brain.eval.evaluate import evaluate, format_table, load_actor, policy_act_fn
from swarm_brain.utils.config import load_config
from swarm_brain.utils.device import resolve_device
from swarm_brain.utils.run import git_info
from swarm_brain.viz.record import npz_to_json
from swarm_brain.viz.render_mp4 import render_world

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default=None, help="train.py checkpoint (omit to evaluate baselines only)")
    p.add_argument("--task", default="circle_swap")
    p.add_argument("--num_drones", type=int, default=8)
    p.add_argument("--num_envs", type=int, default=256)
    p.add_argument("--baselines", default="rvo,apf,boids", help="comma list; empty for none")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--record", type=int, default=0, help="number of worlds to record per method")
    p.add_argument("--video", action="store_true", help="render recorded world 0 of each method to MP4")
    p.add_argument("--name", default="eval")
    p.add_argument("--log", default=None, help="markdown file to append the results table to")
    args, overrides = p.parse_known_args()

    device = resolve_device(args.device)
    cfg = load_config([f"task={args.task}", *overrides])
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = REPO / "runs" / f"eval_{stamp}_{args.name}"
    out.mkdir(parents=True, exist_ok=True)

    methods: list[tuple[str, object]] = []
    if args.checkpoint:
        actor, train_cfg = load_actor(args.checkpoint, device)
        methods.append((f"mappo ({train_cfg.task.name}, N={train_cfg.env.num_drones})", policy_act_fn(actor)))
    for b in filter(None, args.baselines.split(",")):
        methods.append((b, make_baseline(b, cfg.sim)))

    rows, seps = [], {}
    for label, fn in methods:
        summary, metrics, rec = evaluate(
            cfg, fn, args.num_envs, args.num_drones, device, seed=args.seed, record_worlds=args.record
        )
        summary.update({"method": label, "num_drones": args.num_drones})
        rows.append(summary)
        seps[label] = metrics.min_sep_samples().numpy()
        print(
            f"[eval] {label:28s} success {summary['success_rate']:.3f} coll/drone-min "
            f"{summary['collisions_per_drone_min']:.3f} min-sep p05 {summary['min_sep_p05']:.3f}",
            flush=True,
        )
        if rec is not None:
            slug = label.split(" ")[0]
            npz = rec.save_npz(
                out / "recordings" / f"{slug}.npz", label=f"{label} — {args.task} N={args.num_drones}"
            )
            npz_to_json(npz, out / "recordings" / f"{slug}.json")
            if args.video:
                render_world(
                    npz, out / "videos" / f"{slug}.mp4", title=f"{label} — {args.task}, N={args.num_drones}"
                )

    table = format_table(rows)
    print(table)
    (out / "results.json").write_text(json.dumps(rows, indent=2))
    (out / "results.md").write_text(table + "\n")

    fig, ax = plt.subplots(figsize=(7, 4))
    for label, s in seps.items():
        ax.hist(s, bins=40, range=(0, 1.5), histtype="step", lw=1.5, label=label)
    ax.axvline(2 * float(cfg.sim.drone.radius), color="k", ls="--", lw=1, label="contact (2r)")
    ax.set_xlabel("per-drone minimum separation over the episode [m]")
    ax.set_ylabel("drones")
    ax.set_title(f"{args.task}, N={args.num_drones}, {args.num_envs} episodes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "min_sep_hist.png", dpi=110)

    if args.log:
        g = git_info()
        cmd = " ".join(["python scripts/eval.py", *[a for a in __import__("sys").argv[1:]]])
        entry = (
            f"\n## {dt.date.today().isoformat()} — eval: {args.task}, N={args.num_drones}\n"
            f"- Command: `{cmd}`\n"
            f"- Git: {g['commit'][:7]}{' (dirty)' if g['dirty'] == 'True' else ''}; device {device.type}; "
            f"{args.num_envs} episodes per method, seed {args.seed}; outputs `{out.relative_to(REPO)}`\n\n"
            f"{table}\n"
        )
        with open(args.log, "a") as f:
            f.write(entry)
    print(f"[eval] wrote {out}")


if __name__ == "__main__":
    main()
