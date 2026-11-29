"""Render a recorded trajectory (``.npz`` from ``scripts/eval.py --record``) to MP4 and/or viewer JSON.

Examples:
    python scripts/render.py runs/eval_.../recordings/mappo.npz --world 1 --mp4 out.mp4
    python scripts/render.py runs/eval_.../recordings/rvo.npz --json rvo.json

Open the JSON in ``swarm_brain/viz/replay_viewer/index.html`` (file picker or drag and drop).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from swarm_brain.viz.record import npz_to_json
from swarm_brain.viz.render_mp4 import render_world


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("npz", type=Path)
    p.add_argument("--world", type=int, default=0)
    p.add_argument("--mp4", type=Path, default=None)
    p.add_argument("--json", type=Path, default=None)
    p.add_argument("--fps", type=int, default=20)
    args = p.parse_args()
    if args.mp4 is None and args.json is None:
        args.mp4 = args.npz.with_suffix(f".w{args.world}.mp4")
    if args.mp4:
        print("wrote", render_world(args.npz, args.mp4, world=args.world, fps=args.fps))
    if args.json:
        print("wrote", npz_to_json(args.npz, args.json))


if __name__ == "__main__":
    main()
