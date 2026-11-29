"""Episode metrics accumulated on device while a batch of worlds plays exactly one episode each.

Definitions (per world, first episode only; worlds that already finished are frozen):
- **success rate**: fraction of drones that reached their goal and never collided.
- **reach rate**: fraction of drones that reached their goal (collisions allowed).
- **collisions per drone-minute**: physical collision events (rising edges of a drone's collision flag,
  counted while alive) divided by alive drone-time in minutes.
- **minimum separation**: for each drone, the smallest centre-to-centre distance to any other alive drone
  over the episode (one sample per drone; the distribution over drones is reported as percentiles).
- **time to goal**: seconds until a drone first reaches its goal, over drones that reached it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor

from swarm_brain.sim.collision import pairwise


@dataclass
class EpisodeMetrics:
    """On-device accumulators for ``E`` worlds x ``N`` drones.

    Call ``update(info, pos, alive)`` after every ``env.step`` with the pre-reset positions
    (``info["final_state"][..., :3]``) and ``info["alive"]``; then ``summary()`` once.
    """

    num_envs: int
    num_drones: int
    policy_dt: float
    device: torch.device
    finished: Tensor = field(init=False)
    reached: Tensor = field(init=False)
    collided: Tensor = field(init=False)
    events: Tensor = field(init=False)
    alive_steps: Tensor = field(init=False)
    min_sep: Tensor = field(init=False)
    reach_step: Tensor = field(init=False)
    episode_steps: Tensor = field(init=False)
    _prev_coll: Tensor = field(init=False)
    _t: int = field(init=False, default=0)

    def __post_init__(self) -> None:
        E, N, d = self.num_envs, self.num_drones, self.device
        self.finished = torch.zeros(E, dtype=torch.bool, device=d)
        self.reached = torch.zeros(E, N, dtype=torch.bool, device=d)
        self.collided = torch.zeros(E, N, dtype=torch.bool, device=d)
        self.events = torch.zeros(E, N, device=d)
        self.alive_steps = torch.zeros(E, N, device=d)
        self.min_sep = torch.full((E, N), float("inf"), device=d)
        self.reach_step = torch.full((E, N), -1, dtype=torch.long, device=d)
        self.episode_steps = torch.zeros(E, dtype=torch.long, device=d)
        self._prev_coll = torch.zeros(E, N, dtype=torch.bool, device=d)

    @torch.no_grad()
    def update(self, info: dict, pos: Tensor, alive: Tensor) -> None:
        """Fold in one env step.

        Args:
            info: ``env.step`` info dict.
            pos: ``[E, N, 3]`` positions at the end of the step, before auto-reset.
            alive: ``[E, N]`` drones alive at the *start* of the step (so the distance at which a drone
                crashed still counts toward minimum separation).
        """
        self._t += 1
        live = ~self.finished  # worlds still in their first episode
        lw = live[:, None]
        alive_before = info["alive"]
        coll = info["collisions"]["any"] & alive_before
        self.events += (coll & ~self._prev_coll & lw).float()
        self._prev_coll = coll
        self.collided |= coll & lw
        self.alive_steps += (alive_before & lw).float()

        _, dist = pairwise(pos)
        N = pos.shape[1]
        valid = alive[:, :, None] & alive[:, None, :] & ~torch.eye(N, dtype=torch.bool, device=pos.device)
        d = dist.masked_fill(~valid, float("inf")).min(-1).values
        self.min_sep = torch.where(lw & alive, torch.minimum(self.min_sep, d), self.min_sep)

        succ = info["success"]
        first = succ & (self.reach_step < 0) & lw
        self.reach_step = torch.where(first, torch.full_like(self.reach_step, self._t), self.reach_step)
        self.reached |= succ & lw

        done = info["episode_done"] & live
        self.episode_steps = torch.where(done, info["episode_length"], self.episode_steps)
        self.finished |= info["episode_done"]

    def summary(self) -> dict[str, float]:
        """Aggregate metrics over all worlds (host floats)."""
        ok = self.reached & ~self.collided
        minutes = self.alive_steps.sum() * self.policy_dt / 60.0
        sep = self.min_sep[torch.isfinite(self.min_sep)]
        q = (
            torch.quantile(sep, torch.tensor([0.05, 0.5], device=sep.device)).tolist()
            if sep.numel()
            else [float("nan")] * 2
        )
        reached_t = self.reach_step[self.reach_step > 0].float() * self.policy_dt
        return {
            "episodes": float(self.num_envs),
            "all_finished": float(self.finished.all().item()),
            "success_rate": ok.float().mean().item(),
            "reach_rate": self.reached.float().mean().item(),
            "collision_rate": self.collided.float().mean().item(),
            "collisions_per_drone_min": (self.events.sum() / minutes.clamp(min=1e-9)).item(),
            "min_sep_min": sep.min().item() if sep.numel() else float("nan"),
            "min_sep_p05": q[0],
            "min_sep_p50": q[1],
            "time_to_goal_mean": reached_t.mean().item() if reached_t.numel() else float("nan"),
            "episode_seconds_mean": (self.episode_steps.float().mean() * self.policy_dt).item(),
        }

    def min_sep_samples(self) -> Tensor:
        """Per-drone minimum separations (finite only), for histograms. 1-D CPU tensor."""
        return self.min_sep[torch.isfinite(self.min_sep)].cpu()
