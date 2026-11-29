"""Shared fixtures."""

from __future__ import annotations

import pytest
import torch
from omegaconf import DictConfig

from swarm_brain.sim.core import SwarmSim
from swarm_brain.utils.config import load_config
from swarm_brain.utils.seeding import make_generator

CPU = torch.device("cpu")


def make_cfg(*overrides: str) -> DictConfig:
    return load_config(list(overrides))


def make_sim(num_envs: int = 4, num_drones: int = 4, *overrides: str, seed: int = 0) -> SwarmSim:
    cfg = make_cfg(*overrides)
    return SwarmSim(cfg.sim, num_envs, num_drones, CPU, make_generator(seed, CPU))


@pytest.fixture
def gen() -> torch.Generator:
    return make_generator(0, CPU)
