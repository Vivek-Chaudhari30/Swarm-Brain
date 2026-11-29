"""Task interface: spawn, goals, reward, termination, extra observations.

A Task never steps physics. ``SwarmEnv`` calls it in this order each policy step:
``reward`` -> ``terminated`` -> (for finished worlds) ``spawn`` via ``SwarmSim.reset`` then ``reset``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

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
