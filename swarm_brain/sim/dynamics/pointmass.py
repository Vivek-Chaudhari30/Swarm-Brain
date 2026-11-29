"""3D double integrator with linear drag (Phase 1 vehicle model)."""

from __future__ import annotations

from torch import Tensor

from swarm_brain.control.velocity_tracker import VelocityTracker


class PointMassDynamics:
    """``dv/dt = u + d - drag * v``, ``dp/dt = v``, integrated with semi-implicit Euler.

    Gravity is assumed cancelled by the (virtual) thrust controller, so ``u`` is the net commanded
    acceleration. One step: ``v' = v + dt (u + d - drag v)``, ``p' = p + dt v'``.

    Args:
        drag: linear drag coefficient, 1/s.
    """

    def __init__(self, drag: float) -> None:
        if drag < 0:
            raise ValueError("drag must be non-negative")
        self.drag = drag

    def step(
        self, pos: Tensor, vel: Tensor, accel: Tensor, disturbance: Tensor, dt: float
    ) -> tuple[Tensor, Tensor]:
        """Advance one physics step.

        Args:
            pos: ``[E, N, 3]`` m. vel: ``[E, N, 3]`` m/s. accel: ``[E, N, 3]`` m/s^2.
            disturbance: broadcastable to ``[E, N, 3]``, m/s^2.
            dt: s.

        Returns:
            ``(pos, vel)``, each ``[E, N, 3]``.
        """
        vel = vel + dt * (accel + disturbance - self.drag * vel)
        pos = pos + dt * vel
        return pos, vel


class PointMassVehicle:
    """``VelocityTracker`` feeding ``PointMassDynamics``; implements ``Vehicle``."""

    def __init__(self, controller: VelocityTracker, dynamics: PointMassDynamics) -> None:
        self.controller = controller
        self.dynamics = dynamics

    def step(
        self, pos: Tensor, vel: Tensor, v_cmd: Tensor, disturbance: Tensor, dt: float
    ) -> tuple[Tensor, Tensor]:
        """See ``Vehicle.step``. Shapes ``[E, N, 3]``."""
        accel = self.controller(vel, v_cmd)
        return self.dynamics.step(pos, vel, accel, disturbance, dt)
