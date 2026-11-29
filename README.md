# Swarm Brain

GPU-first multi-agent reinforcement learning for drone swarms. One small policy, shared by every drone,
trained with MAPPO and a centralized critic in a batched pure-PyTorch simulator. The research bet: train on
8 drones, run unchanged on 4–64 drones and under packet loss. Simulation first; real Crazyflies later.

**Status:** M1 (simulator, comm, env, benchmark). See `docs/architecture.md` for the design and milestones, and
`docs/experiments.md` for the run log.

## Install

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Develop

```bash
ruff check . && ruff format --check .
pytest -q
```

## Layout

```
configs/      Hydra configs: config.yaml, sim/, task/, algo/, policy/
swarm_brain/  sim/ comm/ tasks/ envs/ policy/ algos/ control/ baselines/ eval/ viz/ deploy/ utils/
scripts/      train.py, eval.py, benchmark_sim.py, render.py
tests/        pytest suite (CPU)
docs/         architecture.md, experiments.md, research/
```

Runs land in `runs/<timestamp>_<name>/` with the resolved config and git hash. Training is headless
(SSH + tmux); videos are MP4 files and `swarm_brain/viz/replay_viewer/index.html` replays trajectories in 3D.
