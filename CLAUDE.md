# Swarm Brain: Project Rules

GPU-first multi-agent RL for drone swarms. One small shared policy (decentralized execution), trained with
MAPPO and a centralized critic (centralized training). Train at N=8, generalize to N=4..64 and to packet loss
without retraining. Simulation first; real Crazyflies much later.

The researcher owns research decisions. The engineer (Claude) builds, tests, and reports. Full design:
`docs/architecture.md`. Run log: `docs/experiments.md`. Background research: `docs/research/`.

## Hard constraints
- **Pure PyTorch.** All sim state lives on device as batched tensors shaped `[E, N, ...]`
  (E = parallel worlds, N = drones). No Python loops over envs or agents in the hot path.
  No CPU<->GPU transfers (`.item()`, `.cpu()`, `.numpy()`, printing tensors) inside the rollout loop.
- **Device-agnostic:** `cuda`, `mps`, `cpu`. float32 everywhere (MPS has no float64). Tests must pass on CPU.
- **Target:** one shared RTX A6000 (48 GB), headless, over SSH, training inside tmux. All rendering is
  headless: MP4 files plus the static HTML replay viewer. Never call `plt.show()`; use the `Agg` backend.
- Python 3.11, `pyproject.toml`, `pip install -e ".[dev]"`.
- Hydra configs, TensorBoard logging (wandb optional behind a flag), pytest, ruff, GitHub Actions CI on CPU.
- **Reproducible:** global seeding; every run saves resolved config + git hash under `runs/<timestamp>_<name>/`.

## Conventions
- Small, typed, documented modules. **Every docstring that touches tensors states their shapes**,
  e.g. `pos: [E, N, 3] float32, world frame, metres`.
- Units: SI (m, s, m/s, m/s^2). World frame is ENU-style: z up, ground at z = 0.
- Masks are `bool` tensors; `True` means valid / alive / received.
- Randomness in the hot path uses an explicit `torch.Generator` owned by the sim, never global RNG.
- Resets are masked: `reset(env_mask: [E] bool)` touches only masked worlds.
- Swappable pieces sit behind small interfaces: vehicle model (`control/` + `sim/dynamics/`), `Task`,
  comm network. The point-mass will be replaced by 6-DoF quadrotor dynamics behind the same interface.

## Never do silently
- Change physics, reward, or observation definitions. If the brief is wrong or underspecified, stop,
  explain, propose a fix, and wait for the researcher.
- Deviate from the agreed repo layout or build order. Record approved deviations in `docs/architecture.md`.

## Workflow
- Build in milestones M0..M4 (see `docs/architecture.md`). **Stop and report after each milestone, then wait
  for a go-ahead.** Commit after each milestone with a clear message.
- Keep `docs/experiments.md` as a dated run log (date, git hash, config overrides, result, notes).
- Before reporting a milestone: `ruff check .`, `ruff format --check .`, `pytest -q` all green on CPU.
- Large outputs (`runs/`, `videos/`, `checkpoints/`, `outputs/`) stay out of git.

## Commands
```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest -q
python scripts/train.py task=goal_reach env.num_envs=64 env.num_drones=4   # from M2
python scripts/benchmark_sim.py --num-envs 2048 --num-drones 8              # from M1
```

## Not yet (keep interfaces ready, do not build)
6-DoF quadrotor with motor lag; domain randomization; formation and coverage tasks; ONNX export to a
ROS 2 / Crazyswarm2 (or cflib) bridge for real Crazyflies.
