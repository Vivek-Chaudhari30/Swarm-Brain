"""First-order velocity tracker: commanded velocity -> commanded acceleration.

This is the controller half of the point-mass vehicle. A quadrotor cascaded controller will replace it later
behind the same vehicle interface (see ``swarm_brain.sim.dynamics.Vehicle``); the policy never sees it.
"""

from __future__ import annotations

from torch import Tensor

from swarm_brain.utils.tensor import clip_norm


class VelocityTracker:
    """First-order lag toward a commanded velocity with acceleration and velocity limits.

    ``a = clip_norm((clip_norm(v_cmd, v_max) - v) / tau + drag_comp * v, a_max)``

    With ``drag_comp`` equal to the true drag coefficient, the closed loop is an exact first-order lag
    ``dv/dt = (v_target - v) / tau`` whenever the acceleration limit is inactive, so steady-state velocity
    equals the (speed-limited) command. Disturbances such as wind are not compensated.

    Args:
        tau: lag time constant in seconds.
        a_max: maximum commanded acceleration norm, m/s^2.
        v_max: maximum commanded speed (norm of the target velocity), m/s.
        drag_comp: nominal linear drag coefficient fed forward, 1/s (architecture.md §10.6).
    """

    def __init__(self, tau: float, a_max: float, v_max: float, drag_comp: float = 0.0) -> None:
        if tau <= 0 or a_max <= 0 or v_max <= 0:
            raise ValueError("tau, a_max and v_max must be positive")
        self.tau = tau
        self.a_max = a_max
        self.v_max = v_max
        self.drag_comp = drag_comp

    def __call__(self, vel: Tensor, v_cmd: Tensor) -> Tensor:
        """Compute commanded acceleration.

        Args:
            vel: ``[E, N, 3]`` current velocity, m/s.
            v_cmd: ``[E, N, 3]`` commanded velocity, m/s.

        Returns:
            ``[E, N, 3]`` commanded acceleration, m/s^2, with norm ``<= a_max``.
        """
        v_target = clip_norm(v_cmd, self.v_max)
        acc = (v_target - vel) / self.tau + self.drag_comp * vel
        return clip_norm(acc, self.a_max)
