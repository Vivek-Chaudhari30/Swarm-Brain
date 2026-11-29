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

    def success(self, sim: SwarmSim) -> Tensor:
        """``[E, N]`` bool per-drone success so far this episode (task-defined; default all False)."""
        return sim.alive.new_zeros(sim.num_envs, sim.num_drones)

    def extra_obs(self, sim: SwarmSim) -> dict[str, Tensor]:
        """Optional extra per-drone observations ``{name: [E, N, D]}``, e.g. a mission-spec vector later."""
        return {}


class GoalTask(Task):
    """Shared logic for tasks where every drone flies to its own goal (goal_reach, circle_swap).

    Subclasses implement ``sample_episode(sim) -> (spawn [E, N, 3], goals [E, N, 3])``. ``spawn`` caches the
    goals drawn together with the spawn points; ``reset`` installs them for the masked worlds.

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

    @abstractmethod
    def sample_episode(self, sim: SwarmSim) -> tuple[Tensor, Tensor]:
        """Fresh ``(spawn, goals)`` for every world, each ``[E, N, 3]`` (only masked rows get used)."""

    def spawn(self, sim: SwarmSim) -> Tensor:
        """``[E, N, 3]`` spawn positions (goals drawn alongside are kept for ``reset``)."""
        pos, self._pending_goals = self.sample_episode(sim)
        return pos

    def reset(self, sim: SwarmSim, env_mask: Tensor) -> None:
        """Install new goals for masked worlds; re-baseline the progress distance; clear ``reached``."""
        goals = self._pending_goals if self._pending_goals is not None else self.sample_episode(sim)[1]
        self._pending_goals = None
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
