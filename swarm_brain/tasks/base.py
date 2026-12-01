"""Task interface: spawn, goals, reward, termination, extra observations.

A Task never steps physics. ``SwarmEnv`` calls it in this order each policy step:
``reward`` -> ``terminated`` -> (for finished worlds) ``spawn`` via ``SwarmSim.reset`` then ``reset``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch
from omegaconf import DictConfig
from torch import Tensor

if TYPE_CHECKING:
    from swarm_brain.sim.collision import CollisionFlags
    from swarm_brain.sim.core import SwarmSim


class Task(ABC):
    """Base class for tasks. All tensors are batched over worlds ``E`` and drones ``N``.

    Attributes:
        goals: ``[E, N, 3]`` per-drone goal positions, m (world frame).
        episode_length: time limit in policy steps.
    """

    goals: Tensor
    episode_length: int

    @abstractmethod
    def spawn(self, sim: SwarmSim) -> Tensor:
        """Initial positions ``[E, N, 3]`` (only rows of worlds being reset are used)."""

    @abstractmethod
    def reset(self, sim: SwarmSim, env_mask: Tensor) -> None:
        """Re-sample task state (goals, ...) for masked worlds ``[E]`` after the sim reset them."""

    @abstractmethod
    def reward(
        self,
        sim: SwarmSim,
        actions: Tensor,
        prev_actions: Tensor,
        collisions: CollisionFlags,
        alive_before: Tensor,
    ) -> Tensor:
        """Per-drone reward ``[E, N]`` for the step just simulated.

        Args:
            actions, prev_actions: ``[E, N, 3]`` normalized actions in ``[-1, 1]``.
            collisions: flags accumulated over the step, ``[E, N]`` each.
            alive_before: ``[E, N]`` bool, alive at the start of the step (dead drones get 0).
        """

    def terminated(self, sim: SwarmSim) -> Tensor:
        """Task-specific world termination ``[E]`` bool (time limits are handled by the env)."""
        return sim.alive.new_zeros(sim.num_envs)

    def active_mask(self, sim: SwarmSim) -> Tensor:
        """``[E, N]`` bool: drone slots that take part in the current episode (default: all)."""
        return sim.alive.new_ones(sim.num_envs, sim.num_drones)

    def success(self, sim: SwarmSim) -> Tensor:
        """``[E, N]`` bool per-drone success so far this episode (task-defined; default all False)."""
        return sim.alive.new_zeros(sim.num_envs, sim.num_drones)

    def extra_obs(self, sim: SwarmSim) -> dict[str, Tensor]:
        """Optional extra per-drone observations ``{name: [E, N, D]}``, e.g. a mission-spec vector later."""
        return {}


class GoalTask(Task):
    """Shared logic for tasks where every drone flies to its own goal (goal_reach, circle_swap).

    Subclasses implement ``sample_episode(sim, counts) -> (spawn [E, N, 3], goals [E, N, 3])``.
    ``spawn`` caches the goals drawn with the spawn points; ``reset`` installs them for the masked worlds.

    **Variable swarm size** (``task.active_drones: [lo, hi]``, default ``null`` = all N): each reset draws an
    active count ``n_e ~ U{lo..hi}`` per world; slots ``i >= n_e`` are inactive for the whole episode. The env
    marks them not alive, so they are invisible to comm, sensing, collisions, rewards, loss and critic.
    Inactive slots are parked 5 m below the ground. This lets one batched env train on many swarm sizes.

    Per-drone reward each policy step (coefficients from ``task.reward``)::

        progress    * (d_prev - d)                       # metres closed toward the goal this step
      + reach_bonus * [first step with d < goal_radius]   # paid once per drone per episode
      + collision   * [any physical collision this step]  # coefficient is negative
      + action_smoothness * ||a_t - a_{t-1}||^2          # coefficient is negative; a in [-1, 1]^3

    A drone that reached its goal keeps flying (the progress term then rewards holding position). The world
    terminates when every drone has reached its goal or died; otherwise the env truncates it at
    ``episode_length``.

    Args:
        cfg: ``task`` config node. sim: the simulator.
    """

    def __init__(self, cfg: DictConfig, sim: SwarmSim) -> None:
        self.cfg = cfg
        self.episode_length = int(cfg.episode_length)
        self.goal_radius = float(cfg.goal_radius)
        self.w_progress = float(cfg.reward.progress)
        self.w_collision = float(cfg.reward.collision)
        self.w_reach = float(cfg.reward.reach_bonus)
        self.w_smooth = float(cfg.reward.action_smoothness)
        E, N = sim.num_envs, sim.num_drones
        self.goals = torch.zeros(E, N, 3, device=sim.device)
        self.prev_dist = torch.zeros(E, N, device=sim.device)
        self.reached = torch.zeros(E, N, dtype=torch.bool, device=sim.device)
        self._pending_goals: Tensor | None = None
        ad = cfg.get("active_drones", None)
        self.active_range = None if ad is None else (int(ad[0]), int(ad[1]))
        if self.active_range is not None and not (1 <= self.active_range[0] <= self.active_range[1] <= N):
            raise ValueError(f"task.active_drones must satisfy 1 <= lo <= hi <= num_drones={N}")
        self.max_active = N if self.active_range is None else self.active_range[1]
        self.active = torch.ones(E, N, dtype=torch.bool, device=sim.device)
        self._pending_active: Tensor | None = None

    @abstractmethod
    def sample_episode(self, sim: SwarmSim, counts: Tensor) -> tuple[Tensor, Tensor]:
        """Fresh ``(spawn, goals)`` for every world, each ``[E, N, 3]`` (only masked rows get used).

        Args:
            counts: ``[E]`` int64 active drones per world; only slots ``i < counts[e]`` need valid values.
        """

    def sample_counts(self, sim: SwarmSim) -> Tensor:
        """``[E]`` int64 active-drone counts for new episodes."""
        E, N = sim.num_envs, sim.num_drones
        if self.active_range is None:
            return torch.full((E,), N, dtype=torch.long, device=sim.device)
        lo, hi = self.active_range
        return torch.randint(lo, hi + 1, (E,), generator=sim.gen, device=sim.device)

    def spawn(self, sim: SwarmSim) -> Tensor:
        """``[E, N, 3]`` spawn positions; goals and the active mask drawn alongside are kept for ``reset``."""
        counts = self.sample_counts(sim)
        active = torch.arange(sim.num_drones, device=sim.device)[None, :] < counts[:, None]  # [E, N]
        pos, goals = self.sample_episode(sim, counts)
        park = torch.zeros_like(pos)
        park[..., 2] = -5.0
        a3 = active[..., None]
        self._pending_goals = torch.where(a3, goals, park)
        self._pending_active = active
        return torch.where(a3, pos, park)

    def active_mask(self, sim: SwarmSim) -> Tensor:
        """``[E, N]`` bool active slots of the current episodes."""
        return self.active

    def reset(self, sim: SwarmSim, env_mask: Tensor) -> None:
        """Install new goals for masked worlds; re-baseline the progress distance; clear ``reached``."""
        if self._pending_goals is None:
            self.spawn(sim)
        goals, active = self._pending_goals, self._pending_active
        self._pending_goals = self._pending_active = None
        self.active = torch.where(env_mask[:, None], active, self.active)
        self.goals = torch.where(env_mask[:, None, None], goals, self.goals)
        dist = torch.linalg.vector_norm(self.goals - sim.pos, dim=-1)
        self.prev_dist = torch.where(env_mask[:, None], dist, self.prev_dist)
        self.reached = torch.where(env_mask[:, None], torch.zeros_like(self.reached), self.reached)

    def reward(
        self,
        sim: SwarmSim,
        actions: Tensor,
        prev_actions: Tensor,
        collisions: CollisionFlags,
        alive_before: Tensor,
    ) -> Tensor:
        """``[E, N]`` reward (see class docstring); zero for drones dead before the step."""
        dist = torch.linalg.vector_norm(self.goals - sim.pos, dim=-1)
        newly = (dist < self.goal_radius) & ~self.reached & alive_before
        self.reached = self.reached | newly
        smooth = (actions - prev_actions).pow(2).sum(-1)
        r = (
            self.w_progress * (self.prev_dist - dist)
            + self.w_reach * newly.float()
            + self.w_collision * collisions.any.float()
            + self.w_smooth * smooth
        )
        self.prev_dist = dist
        return r * alive_before.float()

    def success(self, sim: SwarmSim) -> Tensor:
        """``[E, N]`` bool: drone has reached its goal this episode."""
        return self.reached

    def terminated(self, sim: SwarmSim) -> Tensor:
        """``[E]`` bool: every drone has reached its goal or died."""
        return (self.reached | ~sim.alive).all(-1)
