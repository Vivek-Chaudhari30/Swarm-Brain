# Swarm Brain

GPU-first multi-agent reinforcement learning for drone swarms. One small policy, shared by every drone,
trained with MAPPO and a centralized critic in a batched pure-PyTorch simulator. The research bet: train on
8 drones, run unchanged on 4–64 drones and under packet loss. Simulation first; real Crazyflies later.

**Status:** M4 (simulator, MAPPO, circle_swap, baselines, eval, viz, generalization sweeps). See `docs/architecture.md` for the design and milestones, and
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

## Train, evaluate, replay

```bash
python scripts/train.py name=cs_n8 task=circle_swap env.num_drones=8          # E=2048 by default (A6000)
python scripts/eval.py --checkpoint runs/<run>/checkpoints/latest.pt --task circle_swap \
    --num_drones 8 --num_envs 256 --baselines rvo,apf,boids --record 3 --video --log docs/experiments.md
python scripts/render.py runs/eval_<...>/recordings/mappo.npz --world 1 --mp4 swap.mp4
python -m swarm_brain.eval.scaling --checkpoint <ckpt> --sweep n --values 4,8,16,32,64 --log docs/experiments.md
python -m swarm_brain.eval.scaling --checkpoint <ckpt> --sweep loss --values 0,0.1,0.2,0.3,0.4,0.5
```

The 3D replay viewer is `swarm_brain/viz/replay_viewer/index.html`. Open it directly and pick a recording's `.json`, or
serve the repo (`python -m http.server 8765`) and open
`http://localhost:8765/swarm_brain/viz/replay_viewer/index.html?file=/runs/<eval>/recordings/mappo.json`.
