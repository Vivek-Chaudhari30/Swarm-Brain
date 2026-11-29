"""Record trajectories of a few worlds during evaluation and save them as ``.npz`` / replay-viewer JSON."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


class TrajectoryRecorder:
    """Collects positions and alive flags of selected worlds for their first episode.

    Frame 0 is the reset state; frame ``t`` is the pre-reset state after step ``t``. Recording of a world
    stops after its episode ends, so later frames repeat the last one (``length[w]`` gives the real length).

    Args:
        worlds: indices of worlds to record.
        sim: the env's ``SwarmSim`` (for bounds, radius, obstacles). goals: ``[E, N, 3]`` at reset.
    """

    def __init__(self, worlds: list[int], sim, goals: Tensor) -> None:
        self.idx = torch.tensor(worlds, device=sim.device)
        self.meta = {
            "dt": sim.policy_dt,
            "radius": sim.radius,
            "bounds_min": sim.world.bounds_min.tolist(),
            "bounds_max": sim.world.bounds_max.tolist(),
        }
        self.goals = goals[self.idx].clone()
        self.obstacles = sim.world.obstacles[self.idx].clone()
        self.obstacle_mask = sim.world.obstacle_mask[self.idx].clone()
        self.pos = [sim.pos[self.idx].clone()]
        self.alive = [sim.alive[self.idx].clone()]
        self.collided = [torch.zeros_like(self.alive[0])]
        self.active = torch.ones(len(worlds), dtype=torch.bool, device=sim.device)
        self.length = torch.zeros(len(worlds), dtype=torch.long, device=sim.device)

    def update(self, info: dict) -> None:
        """Append one frame from ``env.step`` info (uses ``final_state`` = pre-reset state)."""
        fs = info["final_state"][self.idx]
        a = self.active[:, None]
        self.pos.append(torch.where(a[..., None], fs[..., :3], self.pos[-1]))
        self.alive.append(torch.where(a, fs[..., 9] > 0.5, self.alive[-1]))
        coll = info["collisions"]["any"][self.idx]
        self.collided.append(torch.where(a, self.collided[-1] | coll, self.collided[-1]))
        self.length = self.length + self.active.long()
        self.active = self.active & ~info["episode_done"][self.idx]

    def arrays(self) -> dict[str, np.ndarray]:
        """``pos [W, T+1, N, 3]``, ``alive``/``collided [W, T+1, N]``, ``goals [W, N, 3]``, obstacles, ...."""
        return {
            "pos": torch.stack(self.pos, 1).cpu().numpy(),
            "alive": torch.stack(self.alive, 1).cpu().numpy(),
            "collided": torch.stack(self.collided, 1).cpu().numpy(),
            "goals": self.goals.cpu().numpy(),
            "obstacles": self.obstacles.cpu().numpy(),
            "obstacle_mask": self.obstacle_mask.cpu().numpy(),
            "length": self.length.cpu().numpy(),
            "dt": np.array(self.meta["dt"]),
            "radius": np.array(self.meta["radius"]),
            "bounds_min": np.array(self.meta["bounds_min"]),
            "bounds_max": np.array(self.meta["bounds_max"]),
        }

    def save_npz(self, path: Path, label: str = "") -> Path:
        """Write ``.npz`` (plus a ``label`` string)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, label=np.array(label), **self.arrays())
        return path


def npz_to_json(npz_path: Path, json_path: Path) -> Path:
    """Convert a recorded ``.npz`` into the replay viewer's JSON format (positions rounded to mm)."""
    d = np.load(npz_path)
    worlds = []
    for w in range(d["pos"].shape[0]):
        L = int(d["length"][w]) + 1
        obst = [
            o.round(3).tolist() for o, m in zip(d["obstacles"][w], d["obstacle_mask"][w], strict=True) if m
        ]
        worlds.append(
            {
                "pos": d["pos"][w, :L].round(3).tolist(),
                "alive": d["alive"][w, :L].astype(int).tolist(),
                "collided": d["collided"][w, :L].astype(int).tolist(),
                "goals": d["goals"][w].round(3).tolist(),
                "obstacles": obst,
            }
        )
    out = {
        "label": str(d["label"]) if "label" in d else npz_path.stem,
        "dt": float(d["dt"]),
        "radius": float(d["radius"]),
        "bounds_min": d["bounds_min"].tolist(),
        "bounds_max": d["bounds_max"].tolist(),
        "worlds": worlds,
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(out, separators=(",", ":")))
    return json_path
