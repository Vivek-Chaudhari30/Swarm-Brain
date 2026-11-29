"""Point-mass dynamics and velocity tracker."""

from __future__ import annotations

import math

import torch

from swarm_brain.control.velocity_tracker import VelocityTracker
from swarm_brain.sim.dynamics.pointmass import PointMassDynamics, PointMassVehicle

DT = 0.01


def test_zero_action_zero_drag_keeps_constant_velocity() -> None:
    dyn = PointMassDynamics(drag=0.0)
    v0 = torch.tensor([[[0.3, -0.2, 0.1]]])
    pos, vel = torch.zeros(1, 1, 3), v0.clone()
    for _ in range(500):
        pos, vel = dyn.step(pos, vel, torch.zeros_like(vel), torch.zeros(1, 1, 3), DT)
    torch.testing.assert_close(vel, v0)
    torch.testing.assert_close(pos, v0 * 500 * DT, rtol=1e-5, atol=1e-5)


def test_drag_decay_matches_discrete_and_continuous_solution() -> None:
    c = 0.5
    dyn = PointMassDynamics(drag=c)
    v0 = torch.tensor([[[1.0, -2.0, 0.5]]])
    vel, pos = v0.clone(), torch.zeros(1, 1, 3)
    steps = 200
    for _ in range(steps):
        pos, vel = dyn.step(pos, vel, torch.zeros_like(vel), torch.zeros(1, 1, 3), DT)
    torch.testing.assert_close(vel, v0 * (1 - c * DT) ** steps, rtol=1e-5, atol=1e-6)  # exact discrete
    torch.testing.assert_close(vel, v0 * math.exp(-c * steps * DT), rtol=5e-3, atol=1e-4)  # continuous


def test_tracker_converges_to_command_within_limits() -> None:
    drag, tau, a_max, v_max = 0.3, 0.2, 4.0, 1.0
    tracker = VelocityTracker(tau=tau, a_max=a_max, v_max=v_max, drag_comp=drag)
    vehicle = PointMassVehicle(tracker, PointMassDynamics(drag))
    v_cmd = torch.tensor([[[0.6, -0.4, 0.2], [3.0, 0.0, 0.0]]])  # second exceeds v_max
    pos, vel = torch.zeros(1, 2, 3), torch.zeros(1, 2, 3)
    max_acc, max_speed = 0.0, 0.0
    for _ in range(300):  # 3 s = 15 tau
        acc = tracker(vel, v_cmd)
        max_acc = max(max_acc, acc.norm(dim=-1).max().item())
        pos, vel = vehicle.step(pos, vel, v_cmd, torch.zeros(1, 1, 3), DT)
        max_speed = max(max_speed, vel.norm(dim=-1).max().item())
    assert max_acc <= a_max + 1e-5
    assert max_speed <= v_max + 1e-5
    torch.testing.assert_close(vel[0, 0], v_cmd[0, 0], atol=1e-4, rtol=0)
    torch.testing.assert_close(vel[0, 1], torch.tensor([v_max, 0.0, 0.0]), atol=1e-4, rtol=0)


def test_tracker_first_order_lag_time_constant() -> None:
    tau = 0.2
    tracker = VelocityTracker(tau=tau, a_max=100.0, v_max=1.0, drag_comp=0.0)
    vehicle = PointMassVehicle(tracker, PointMassDynamics(0.0))
    v_cmd = torch.tensor([[[0.5, 0.0, 0.0]]])
    pos, vel = torch.zeros(1, 1, 3), torch.zeros(1, 1, 3)
    for _ in range(int(tau / DT)):
        pos, vel = vehicle.step(pos, vel, v_cmd, torch.zeros(1, 1, 3), DT)
    # after one time constant: 1 - (1 - dt/tau)^(tau/dt) ~= 1 - e^-1
    assert abs(vel[0, 0, 0].item() / 0.5 - (1 - (1 - DT / tau) ** int(tau / DT))) < 1e-5
