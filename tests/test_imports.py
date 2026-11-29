"""M0 smoke test: every package module imports cleanly."""

import importlib
import pkgutil

import swarm_brain


def test_all_modules_import() -> None:
    names = [m.name for m in pkgutil.walk_packages(swarm_brain.__path__, prefix="swarm_brain.")]
    assert "swarm_brain.sim.core" in names
    for name in names:
        importlib.import_module(name)


def test_hydra_config_composes() -> None:
    from pathlib import Path

    from hydra import compose, initialize_config_dir

    cfg_dir = str(Path(__file__).resolve().parents[1] / "configs")
    with initialize_config_dir(config_dir=cfg_dir, version_base="1.3"):
        cfg = compose(config_name="config", overrides=["algo=ippo", "task=circle_swap"])
    assert cfg.algo.critic == "local"
    assert cfg.task.name == "circle_swap"
    assert cfg.sim.physics_dt * cfg.sim.decimation == 0.05
