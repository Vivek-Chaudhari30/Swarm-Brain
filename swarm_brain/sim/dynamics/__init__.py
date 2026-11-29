"""Vehicle dynamics models behind one interface.

The simulator only calls ``Vehicle.step``. A vehicle bundles a low-level controller (velocity command ->
actuator input) with a dynamics model (actuator input -> motion). The Phase 1 vehicle is
``PointMassVehicle`` (``VelocityTracker`` + ``PointMassDynamics``); a 6-DoF quadrotor with motor lag will
implement the same protocol later.
"""

from __future__ import annotations

from typing import Protocol

from torch import Tensor


class Vehicle(Protocol):
    """Controller + dynamics pair advanced by one physics step."""

    def step(
        self, pos: Tensor, vel: Tensor, v_cmd: Tensor, disturbance: Tensor, dt: float
    ) -> tuple[Tensor, Tensor]:
        """Advance one physics step.

        Args:
            pos: ``[E, N, 3]`` position, m.
            vel: ``[E, N, 3]`` velocity, m/s.
            v_cmd: ``[E, N, 3]`` commanded velocity, m/s.
            disturbance: ``[E, N, 3]`` or broadcastable (e.g. ``[E, 1, 3]``) external acceleration, m/s^2.
            dt: physics step, s.

        Returns:
            ``(pos, vel)`` after the step, same shapes.
        """
        ...
