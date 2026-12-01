"""SwarmEnv: glues SwarmSim + Task + CommNetwork into a batched RL environment.

API (all tensors on ``env.device``):
    ``obs = env.reset()``
    ``obs, rewards, dones, info = env.step(actions)``

with ``actions [E, N, 3]`` in ``[-1, 1]`` (scaled by ``v_max``), ``rewards [E, N]`` float32,
``dones [E, N]`` bool. Finished worlds are reset in place; ``obs`` for them is the first observation of the
new episode, and ``info["final_state"]`` holds the critic state just before the reset (for bootstrapping on
time-limit truncation).

Observation dict (actor, local only):
    ``self``          ``[E, N, 16]``  own velocity (3), goal offset (3), height above ground (1),
                                       distances to the 6 arena faces clipped at ``wall_clip`` (6),
                                       previous action (3)
    ``neighbours``    ``[E, N, K, 6]`` K nearest heard neighbours: rel. position (3), rel. velocity (3)
    ``neighbour_mask`` ``[E, N, K]``    bool
    ``obstacles``     ``[E, N, M, 3]`` M nearest cylinders: relative xy (2), radius (1)
    ``obstacle_mask`` ``[E, N, M]``     bool
    ``alive``         ``[E, N]``        bool
Critic:
    ``state``         ``[E, N, 13]``   absolute position (3), velocity (3), goal offset (3), alive (1),
                                       previous action (3)
"""

from __future__ import annotations

from typing import Any

import torch
from omegaconf import DictConfig
from torch import Tensor

from swarm_brain.comm.network import CommNetwork
from swarm_brain.sim.collision import pairwise
from swarm_brain.sim.core import SwarmSim
from swarm_brain.sim.sensors import add_noise, knn_neighbours, knn_obstacles
from swarm_brain.tasks.base import Task
from swarm_brain.tasks.circle_swap import CircleSwapTask
from swarm_brain.tasks.goal_reach import GoalReachTask
from swarm_brain.utils.seeding import make_generator

SELF_DIM = 16
STATE_DIM = 13
NEIGHBOUR_DIM = 6
OBSTACLE_DIM = 3


def make_task(cfg: DictConfig, sim: SwarmSim) -> Task:
    """Build the task named by ``cfg.name``."""
    tasks = {"goal_reach": GoalReachTask, "circle_swap": CircleSwapTask}
    if cfg.name not in tasks:
        raise ValueError(f"unknown task {cfg.name!r}; choose from {sorted(tasks)}")
    return tasks[cfg.name](cfg, sim)


class SwarmEnv:
    """Batched multi-drone environment.

    Args:
        cfg: full composed config (uses ``cfg.sim``, ``cfg.task``, ``cfg.env``, ``cfg.seed``).
        device: torch device.
        num_envs, num_drones, seed: optional overrides of ``cfg.env.*`` / ``cfg.seed``.
        final_obs: also return the full pre-reset observation as ``info["final_obs"]`` (needed only for
            truncation bootstrapping with a local critic, i.e. IPPO; costs one extra observation pass).
    """

    def __init__(
        self,
        cfg: DictConfig,
        device: torch.device | str = "cpu",
        num_envs: int | None = None,
        num_drones: int | None = None,
        seed: int | None = None,
        final_obs: bool = False,
    ) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.num_envs = int(num_envs if num_envs is not None else cfg.env.num_envs)
        self.num_drones = int(num_drones if num_drones is not None else cfg.env.num_drones)
        self.final_obs = final_obs
        self.gen = make_generator(int(seed if seed is not None else cfg.seed), self.device)

        sc = cfg.sim
        self.sim = SwarmSim(sc, self.num_envs, self.num_drones, self.device, self.gen)
        self.task = make_task(cfg.task, self.sim)
        self.comm = CommNetwork(
            self.num_envs,
            self.num_drones,
            radius=float(sc.comm.radius),
            packet_loss=float(sc.comm.packet_loss),
            latency_steps=int(sc.comm.latency_steps),
            device=self.device,
        )
        self.k = int(sc.sensors.num_neighbours)
        self.m = int(sc.sensors.num_obstacles)
        self.select_among_received = bool(sc.sensors.select_among_received)
        self.wall_clip = float(sc.sensors.wall_clip)
        self.noise = {k: float(v) for k, v in sc.sensors.noise_std.items()}
        self.v_max = self.sim.v_max
        self.episode_length = self.task.episode_length

        E, N = self.num_envs, self.num_drones
        self.t = torch.zeros(E, dtype=torch.long, device=self.device)
        self.prev_actions = torch.zeros(E, N, 3, device=self.device)
        self.episode_return = torch.zeros(E, device=self.device)
        self.episode_collided = torch.zeros(E, N, dtype=torch.bool, device=self.device)
        self._eye = torch.eye(N, dtype=torch.bool, device=self.device)

    # ------------------------------------------------------------------ public API
    def reset(self) -> dict[str, Tensor]:
        """Reset every world; return the initial observation dict."""
        mask = self.sim.all_envs()
        self._reset_worlds(mask)
        return self._observe(reset_mask=mask)

    def step(self, actions: Tensor) -> tuple[dict[str, Tensor], Tensor, Tensor, dict[str, Any]]:
        """Advance one policy step for all worlds and auto-reset finished ones.

        Args:
            actions: ``[E, N, 3]`` in ``[-1, 1]`` (clamped); entries for dead drones are ignored.

        Returns:
            ``obs`` dict, ``rewards [E, N]`` float32, ``dones [E, N]`` bool (world finished or drone died this
            step), and ``info`` with:
            ``alive`` ``[E, N]`` (alive at the start of the step, for loss masking),
            ``died`` ``[E, N]``, ``terminated`` / ``truncated`` / ``episode_done`` ``[E]``,
            ``collisions`` (dict of ``[E, N]`` bool), ``collision_counts`` (dict of ``[E]``),
            ``episode_return`` / ``episode_length`` ``[E]`` (valid where ``episode_done``),
            ``success`` ``[E, N]`` (task success flags before auto-reset),
            ``episode_success`` / ``episode_collision_rate`` ``[E]`` (fraction of drones that
            reached their goal / collided at least once, valid where ``episode_done``),
            ``final_state`` ``[E, N, 13]`` (critic state before auto-reset), and ``final_obs`` if enabled.
        """
        actions = actions.clamp(-1.0, 1.0)
        alive_before = self.sim.alive
        flags = self.sim.step(actions * self.v_max)
        died = alive_before & ~self.sim.alive
        self.t = self.t + 1

        rewards = self.task.reward(self.sim, actions, self.prev_actions, flags, alive_before)
        self.prev_actions = actions * self.sim.alive[..., None]

        terminated = self.task.terminated(self.sim) | ~self.sim.alive.any(-1)
        if self.sim.terminate == "episode":
            terminated = terminated | flags.any.any(-1)
        truncated = (self.t >= self.episode_length) & ~terminated
        done_env = terminated | truncated
        dones = done_env[:, None] | died

        self.episode_return = self.episode_return + rewards.mean(-1)
        self.episode_collided = self.episode_collided | flags.any
        info: dict[str, Any] = {
            "alive": alive_before,
            "died": died,
            "terminated": terminated,
            "truncated": truncated,
            "episode_done": done_env,
            "collisions": {
                "drone_drone": flags.drone_drone,
                "drone_obstacle": flags.drone_obstacle,
                "ground": flags.ground,
                "out_of_bounds": flags.out_of_bounds,
                "near_miss": flags.near_miss,
                "any": flags.any,
            },
            "collision_counts": flags.counts(),
            "episode_return": self.episode_return.clone(),
            "episode_length": self.t.clone(),
            "success": self.task.success(self.sim),
            "episode_success": self._active_frac(self.task.success(self.sim)),
            "episode_collision_rate": self._active_frac(self.episode_collided),
            "final_state": self.global_state(),
        }
        if self.final_obs:
            info["final_obs"] = self._observe(peek=True)

        self._reset_worlds(done_env)
        obs = self._observe(reset_mask=done_env)
        return obs, rewards, dones, info

    def global_state(self) -> Tensor:
        """Critic input ``[E, N, 13]``: pos, vel, goal offset, alive, previous action."""
        s = self.sim
        return torch.cat(
            [s.pos, s.vel, self.task.goals - s.pos, s.alive[..., None].float(), self.prev_actions], dim=-1
        )

    # ------------------------------------------------------------------ internals
    def _active_frac(self, flags: Tensor) -> Tensor:
        """``[E]`` fraction of the active drone slots where ``flags [E, N]`` is set."""
        active = self.task.active_mask(self.sim)
        return (flags & active).float().sum(-1) / active.float().sum(-1).clamp(min=1.0)

    def _reset_worlds(self, mask: Tensor) -> None:
        """Masked reset of sim, task and env bookkeeping (branch-free: no host sync)."""
        self.sim.reset(mask, init_pos=self.task.spawn)
        self.task.reset(self.sim, mask)
        # inactive slots (variable swarm size) are never alive in this episode
        self.sim.alive = torch.where(mask[:, None], self.task.active_mask(self.sim), self.sim.alive)
        self.t = torch.where(mask, torch.zeros_like(self.t), self.t)
        self.episode_return = torch.where(mask, torch.zeros_like(self.episode_return), self.episode_return)
        self.episode_collided = self.episode_collided & ~mask[:, None]
        self.prev_actions = torch.where(
            mask[:, None, None], torch.zeros_like(self.prev_actions), self.prev_actions
        )

    def _observe(self, reset_mask: Tensor | None = None, peek: bool = False) -> dict[str, Tensor]:
        """Build the observation dict (see module docstring). ``peek`` leaves the comm buffer untouched."""
        s = self.sim
        pos, vel, alive = s.pos, s.vel, s.alive
        _, dist = pairwise(pos)
        if peek:
            msg = self.comm.peek(pos, vel, dist, alive, self.gen)
        else:
            msg = self.comm.step(pos, vel, dist, alive, self.gen, reset_mask=reset_mask)

        # Neighbours: senders' (possibly delayed) broadcast relative to the receiver's current state.
        rel_pos = msg.pos[:, None, :, :] - pos[:, :, None, :]  # [E, N(i), N(j), 3]
        rel_vel = msg.vel[:, None, :, :] - vel[:, :, None, :]
        select = msg.received if self.select_among_received else alive[:, None, :] & ~self._eye
        nbr, nbr_mask = knn_neighbours(rel_pos, rel_vel, select, msg.received, self.k)
        if self.noise["neighbour_pos"] > 0 or self.noise["neighbour_vel"] > 0:
            nbr = torch.cat(
                [
                    add_noise(nbr[..., :3], self.noise["neighbour_pos"], self.gen, nbr_mask),
                    add_noise(nbr[..., 3:], self.noise["neighbour_vel"], self.gen, nbr_mask),
                ],
                dim=-1,
            )

        obst, obst_mask = knn_obstacles(pos, s.world.obstacles, s.world.obstacle_mask, self.m)
        obst = add_noise(obst, self.noise["obstacle"], self.gen, obst_mask)

        bmin, bmax = s.world.bounds_min, s.world.bounds_max
        walls = torch.cat([pos - bmin, bmax - pos], dim=-1).clamp(max=self.wall_clip)  # [E, N, 6]
        self_obs = torch.cat(
            [
                add_noise(vel, self.noise["self_vel"], self.gen),
                add_noise(self.task.goals - pos, self.noise["goal"], self.gen),
                pos[..., 2:3],
                walls,
                self.prev_actions,
            ],
            dim=-1,
        )
        obs = {
            "self": self_obs,
            "neighbours": nbr,
            "neighbour_mask": nbr_mask,
            "obstacles": obst,
            "obstacle_mask": obst_mask,
            "alive": alive,
            "state": self.global_state(),
        }
        obs.update(self.task.extra_obs(s))
        return obs
