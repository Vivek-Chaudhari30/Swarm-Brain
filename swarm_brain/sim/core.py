"""SwarmSim: batched point-mass swarm physics.

State tensors live on one device: ``pos, vel [E, N, 3]``, ``alive [E, N]``. One ``step`` = one policy step =
``decimation`` physics substeps of ``physics_dt``. Collisions are checked every substep (a drone moves at most
``v_max * physics_dt`` = 1 cm per substep at defaults, well under the 5 cm radius, so no tunnelling).
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from omegaconf import DictConfig
from torch import Tensor

from swarm_brain.control.velocity_tracker import VelocityTracker
from swarm_brain.sim.collision import CollisionFlags, detect_collisions
from swarm_brain.sim.dynamics.pointmass import PointMassDynamics, PointMassVehicle
from swarm_brain.sim.world import World, make_grid, sample_grid_positions

InitPos = Tensor | Callable[["SwarmSim"], Tensor] | None


class SwarmSim:
    """Batched swarm simulator.

    Args:
        cfg: ``sim`` config node (see ``configs/sim/pointmass.yaml``).
        num_envs: E, parallel worlds.
        num_drones: N, drones per world.
        device: torch device.
        gen: generator on ``device``; all sim randomness draws from it.
    """

    TERMINATE_MODES = ("drone", "episode", "none")

    def __init__(
        self, cfg: DictConfig, num_envs: int, num_drones: int, device: torch.device, gen: torch.Generator
    ) -> None:
        self.cfg = cfg
        self.num_envs = num_envs
        self.num_drones = num_drones
        self.device = device
        self.gen = gen

        self.dt = float(cfg.physics_dt)
        self.decimation = int(cfg.decimation)
        self.policy_dt = self.dt * self.decimation
        self.planar = bool(cfg.planar)
        self.radius = float(cfg.drone.radius)
        se = cfg.drone.safety_ellipsoid
        self.ellipsoid = (float(se.horizontal), float(se.vertical)) if se.enabled else None
        self.v_max = float(cfg.controller.v_max)

        self.collision_checks = {
            k: bool(cfg.collision[k]) for k in ("drone_drone", "drone_obstacle", "ground", "out_of_bounds")
        }
        self.terminate = str(cfg.collision.terminate)
        if self.terminate not in self.TERMINATE_MODES:
            raise ValueError(f"collision.terminate must be one of {self.TERMINATE_MODES}")

        drag = float(cfg.drone.drag)
        tracker = VelocityTracker(
            tau=float(cfg.controller.tau),
            a_max=float(cfg.controller.a_max),
            v_max=self.v_max,
            drag_comp=drag if bool(cfg.controller.drag_feedforward) else 0.0,
        )
        self.vehicle = PointMassVehicle(tracker, PointMassDynamics(drag))
        self.world = World(cfg.world, num_envs, device)

        E, N = num_envs, num_drones
        self.pos = torch.zeros(E, N, 3, device=device)
        self.vel = torch.zeros(E, N, 3, device=device)
        self.alive = torch.ones(E, N, dtype=torch.bool, device=device)

        # Default spawn grid (used when no init_pos is given): 0.5 m cells, 0.5 m from every face.
        margin = 0.5
        lo = self.world.bounds_min + margin
        hi = self.world.bounds_max - margin
        lo = torch.stack([lo[0], lo[1], torch.clamp(lo[2], min=margin)])
        self._default_cells = make_grid(lo, hi, spacing=0.5)

    # ------------------------------------------------------------------ reset
    def all_envs(self) -> Tensor:
        """``[E]`` all-True mask."""
        return torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    def sample_positions(self, num: int | None = None) -> Tensor:
        """Collision-free random positions on the default grid, avoiding obstacles: ``[E, num, 3]``."""
        return sample_grid_positions(
            self._default_cells,
            num or self.num_drones,
            self.num_envs,
            self.gen,
            jitter=0.1,
            obstacles=self.world.obstacles,
            obstacle_mask=self.world.obstacle_mask,
            clearance=self.radius + 0.35,
        )

    def reset(self, env_mask: Tensor, init_pos: InitPos = None) -> None:
        """Reset only the masked worlds: obstacles and wind, then drone positions, zero velocity, all alive.

        Args:
            env_mask: ``[E]`` bool.
            init_pos: ``[E, N, 3]`` positions, or a callable ``f(sim) -> [E, N, 3]`` evaluated after the
                world (obstacles) has been re-sampled, or None for ``sample_positions()``. Only rows of
                masked worlds are used.
        """
        self.world.reset(env_mask, self.gen)
        if init_pos is None:
            pos = self.sample_positions()
        elif callable(init_pos):
            pos = init_pos(self)
        else:
            pos = init_pos
        m3 = env_mask[:, None, None]
        self.pos = torch.where(m3, pos, self.pos)
        self.vel = torch.where(m3, torch.zeros_like(self.vel), self.vel)
        self.alive = torch.where(env_mask[:, None], torch.ones_like(self.alive), self.alive)

    # ------------------------------------------------------------------ step
    def detect(self) -> CollisionFlags:
        """Collision flags for the current state, ``[E, N]`` each."""
        return detect_collisions(
            self.pos,
            self.alive,
            self.radius,
            self.world.obstacles,
            self.world.obstacle_mask,
            self.world.bounds_min,
            self.world.bounds_max,
            ellipsoid=self.ellipsoid,
            check=self.collision_checks,
        )

    def step(self, v_cmd: Tensor) -> CollisionFlags:
        """Advance one policy step (``decimation`` physics substeps).

        Dead drones are frozen in place with zero velocity. With ``collision.terminate == "drone"`` a drone
        dies in the substep where it first collides.

        Args:
            v_cmd: ``[E, N, 3]`` commanded velocity, m/s (speed-limited by the tracker).

        Returns:
            ``CollisionFlags`` OR-accumulated over the substeps, ``[E, N]`` each.
        """
        if self.planar:
            v_cmd = v_cmd * v_cmd.new_tensor([1.0, 1.0, 0.0])
        acc: CollisionFlags | None = None
        for _ in range(self.decimation):  # loop over substeps only, never envs or drones
            wind = self.world.step_wind(self.dt, self.gen)[:, None, :]  # [E, 1, 3]
            if self.planar:
                wind = wind * wind.new_tensor([1.0, 1.0, 0.0])
            pos, vel = self.vehicle.step(self.pos, self.vel, v_cmd, wind, self.dt)
            alive3 = self.alive[..., None]
            self.pos = torch.where(alive3, pos, self.pos)
            self.vel = torch.where(alive3, vel, torch.zeros_like(vel))
            flags = self.detect()
            acc = flags if acc is None else acc.merge(flags)
            if self.terminate == "drone":
                self.alive = self.alive & ~flags.any
        assert acc is not None
        return acc
