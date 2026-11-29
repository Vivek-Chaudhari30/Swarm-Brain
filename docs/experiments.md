# Experiment Log

Dated, append-only. Each entry: date, git hash, command / config overrides, result, notes.

## 2026-11-28 — M0 scaffold
- No experiments. Repository, configs, CI and docs created.

## 2026-11-28 — M1 sim throughput (random policy, Apple M5 Pro, torch 2.15)
`python scripts/benchmark_sim.py --num_envs E --num_drones N --steps 200 --device D` (default config:
no obstacles, no wind, no packet loss, latency 0). One env-step = 20 Hz policy step = 5 physics substeps.

| device | E | N | ms/step | env-steps/s | agent-steps/s |
|---|---|---|---|---|---|
| cpu | 256 | 8 | 2.91 | 87,862 | 702,893 |
| cpu | 1024 | 8 | 9.23 | 110,885 | 887,083 |
| mps | 256 | 8 | 1.88 | 136,090 | 1,088,718 |
| mps | 1024 | 8 | 2.77 | 370,210 | 2,961,679 |
| mps | 4096 | 8 | 6.25 | 655,346 | 5,242,770 |
| mps | 256 | 64 | 7.42 | 34,494 | 2,207,622 |
| mps, 0–4 obstacles, 20% loss, latency 2, wind | 1024 | 8 | 8.54 | 119,865 | 958,923 |

Notes: the all-features run is about 3× slower than the default; not profiled yet. Not yet measured on the A6000.

## 2026-11-29 — M2 MAPPO on goal_reach, CPU smoke run
- Command: `python scripts/train.py name=m2_goal_reach_cpu device=cpu env.num_envs=64 env.num_drones=4 algo.total_agent_steps=3000000 logging.log_interval=5`
- Code: M2 working tree on top of 3a9932c (the run's git.txt records the hash and dirty state). Seed 0. Apple M5 Pro CPU, about 7.5k agent-steps/s, 402 s total, 366 PPO iterations.
- Defaults: centralized critic, E=64, N=4, T=32, 4 epochs × 4 minibatches, lr 3e-4 decaying linearly, no obstacles, no loss or latency.

| agent-steps | reward / drone-step | episode return | success | collision rate | ep. length | value loss | expl. var |
|---|---|---|---|---|---|---|---|
| 41k | −0.063 | – | – | – | – | 0.49 | −1.30 |
| 410k | +0.002 | 2.05 | 0.58 | 0.035 | 399 | 0.84 | 0.16 |
| 778k | +0.027 | 8.47 | 0.94 | 0.000 | 287 | 0.34 | 0.24 |
| 1.15M | +0.045 | 11.03 | 1.00 | 0.000 | 206 | 0.26 | 0.24 |
| 1.88M | +0.054 | 11.08 | 1.00 | 0.000 | 183 | 0.21 | 0.50 |
| 2.62M | +0.071 | 11.76 | 1.00 | 0.000 | 198 | 0.18 | 0.67 |
| 3.00M | +0.061 | 10.18 | 0.92 | 0.083 | 163 | 0.12 | 0.78 |

Plot: `docs/figures/m2_goal_reach_cpu.png`. Notes:
- Only about 10 episodes finish per iteration, so the episode metrics are noisy. Episodes that finish early (successes) are over-represented in any one rollout window. A fixed-episode eval arrives with M3.
- 4 drones in a 10×10×3 m arena rarely meet, so this run says little about collision avoidance. That is what circle_swap is for.
