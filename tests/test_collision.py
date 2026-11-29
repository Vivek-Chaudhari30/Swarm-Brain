"""Hand-built collision cases."""

from __future__ import annotations

import torch

from swarm_brain.sim.collision import detect_collisions

R = 0.05
BMIN = torch.tensor([-1.0, -1.0, 0.0])
BMAX = torch.tensor([1.0, 1.0, 2.0])
NO_OBS = torch.zeros(1, 0, 3)
NO_OBS_MASK = torch.zeros(1, 0, dtype=torch.bool)


def _detect(pos, alive=None, obstacles=NO_OBS, omask=NO_OBS_MASK, ellipsoid=None):
    alive = torch.ones(pos.shape[:2], dtype=torch.bool) if alive is None else alive
    return detect_collisions(pos, alive, R, obstacles, omask, BMIN, BMAX, ellipsoid=ellipsoid)


def test_drone_drone_contact_and_counts() -> None:
    pos = torch.tensor([[[0.0, 0, 1], [0.09, 0, 1], [0.0, 0.09, 1], [0.5, 0.5, 1]]])
    f = _detect(pos)
    assert f.drone_drone[0].tolist() == [True, True, True, False]
    assert f.drone_contacts[0].tolist() == [2, 1, 1, 0]  # 1 and 2 are 0.127 m apart: no contact
    assert f.counts()["drone_drone"].item() == 3
    assert not f.ground.any() and not f.out_of_bounds.any()


def test_drone_drone_just_apart() -> None:
    pos = torch.tensor([[[0.0, 0, 1], [0.101, 0, 1]]])
    assert not _detect(pos).drone_drone.any()


def test_dead_drones_do_not_collide() -> None:
    pos = torch.tensor([[[0.0, 0, 1], [0.05, 0, 1]]])
    f = _detect(pos, alive=torch.tensor([[True, False]]))
    assert not f.drone_drone.any()


def test_drone_obstacle_respects_mask() -> None:
    pos = torch.tensor([[[0.0, 0, 1], [0.5, 0.5, 1]]])
    obstacles = torch.tensor([[[0.2, 0.0, 0.16], [0.5, 0.5, 0.3]]])  # drone 0 at 0.2 < 0.16+0.05
    f = _detect(pos, obstacles=obstacles, omask=torch.tensor([[True, False]]))
    assert f.drone_obstacle[0].tolist() == [True, False]


def test_ground_and_out_of_bounds() -> None:
    pos = torch.tensor([[[0.0, 0, 0.04], [1.2, 0, 1], [0, -1.1, 1], [0, 0, 2.1], [0, 0, 1]]])
    f = _detect(pos)
    assert f.ground[0].tolist() == [True, False, False, False, False]
    assert f.out_of_bounds[0].tolist() == [False, True, True, True, False]
    assert f.any[0].tolist() == [True, True, True, True, False]


def test_near_miss_ellipsoid_is_anisotropic() -> None:
    # 0.2 m vertical separation: no contact, but inside a (0.12 h, 0.30 v) ellipsoid
    pos = torch.tensor([[[0.0, 0, 1], [0.0, 0, 1.2], [0.5, 0, 1], [0.65, 0, 1]]])
    f = _detect(pos, ellipsoid=(0.12, 0.30))
    assert not f.drone_drone.any()
    assert f.near_miss[0].tolist() == [True, True, False, False]  # 0.15 m horizontal > 0.12
    assert not f.any.any()  # near miss is not a physical collision
