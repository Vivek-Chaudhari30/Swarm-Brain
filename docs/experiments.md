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

## 2026-11-29 — eval: circle_swap, N=8
- Command: `python scripts/eval.py --checkpoint runs/2026-11-29_01-09-59_m3_circle_swap_n8/checkpoints/latest.pt --task circle_swap --num_drones 8 --num_envs 512 --baselines rvo,apf,boids --device mps --record 3 --video --name m3_circle_swap_n8 --log docs/experiments.md`
- Git: 5099f0a (dirty); device mps; 512 episodes per method, seed 12345; outputs `runs/eval_2026-11-29_01-22-09_m3_circle_swap_n8`

| method | N | success | reach | collided | coll/drone-min | min sep p05 [m] | min sep p50 [m] | min sep min [m] | time to goal [s] |
|---|---|---|---|---|---|---|---|---|---|
| mappo (circle_swap, N=8) | 8 | 0.998 | 0.998 | 0.002 | 0.027 | 0.167 | 0.334 | 0.095 | 4.77 |
| rvo | 8 | 0.999 | 0.999 | 0.001 | 0.012 | 0.199 | 0.248 | 0.098 | 4.73 |
| apf | 8 | 0.990 | 0.990 | 0.000 | 0.000 | 0.338 | 0.362 | 0.286 | 15.97 |
| boids | 8 | 0.932 | 0.932 | 0.068 | 0.322 | 0.099 | 0.153 | 0.093 | 11.95 |

Training run behind this checkpoint, `runs/2026-11-29_01-09-59_m3_circle_swap_n8`:
- `python scripts/train.py name=m3_circle_swap_n8 device=mps task=circle_swap env.num_envs=256 env.num_drones=8 algo.total_agent_steps=30000000 logging.log_interval=10`
- Seed 0, Apple M5 Pro MPS, about 43k agent-steps/s, 713 s total, 457 iterations. Training episode success went
  0.87 → 0.97 → 0.99 at 4M / 8M / 30M agent-steps, and explained variance reached 0.96. Curves in
  `docs/figures/m3_circle_swap_n8_train.png`; min-separation histogram in `docs/figures/m3_circle_swap_n8_min_sep.png`.

Notes:
- At N=8, MAPPO matches the sampling-RVO baseline on success (0.998 vs 0.999) and time to goal (4.8 s vs 4.7 s).
  About 8 of 4096 MAPPO drones collided, against about 4 for RVO. MAPPO's separation is spread wider: its median
  is higher than RVO's but its 5th percentile is lower (0.17 vs 0.20 m), so it sometimes cuts closer.
- APF never collides but takes 3× longer (16 s): drones bunch up near the centre before squeezing through.
  Boids collides on 6.8% of drones.
- Caveats: one training seed and one eval seed. The RVO gains were hand-tuned lightly on this task. The policy
  trained on the same task distribution (different random stream). This is not yet a generalization result;
  that is M4.
