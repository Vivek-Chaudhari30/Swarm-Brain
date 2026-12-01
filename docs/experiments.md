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

## 2026-11-29 — sweep: circle_swap, N
- Command: `python -m swarm_brain.eval.scaling --checkpoint runs/2026-11-29_01-09-59_m3_circle_swap_n8/checkpoints/latest.pt --task circle_swap --sweep n --values 4,8,16,32,64 --num_envs 256 --device mps --name m4_n_sweep --log docs/experiments.md`
- Git: 7b84669 (dirty); device mps; 256 episodes per point and method, seed 12345; outputs `runs/sweep_2026-11-29_01-27-49_m4_n_sweep`; plot `runs/sweep_2026-11-29_01-27-49_m4_n_sweep/n.png`
- Cells: success / fraction of drones that collided / collisions per drone-minute / mean time to goal

| num_drones | mappo (trained N=8) success / collided / coll/min / ttg | rvo success / collided / coll/min / ttg | apf success / collided / coll/min / ttg | boids success / collided / coll/min / ttg |
|---|---|---|---|---|
| 4 | 1.000 / 0.000 / 0.000 / 4.8s | 1.000 / 0.000 / 0.000 / 4.5s | 1.000 / 0.000 / 0.000 / 12.9s | 1.000 / 0.000 / 0.000 / 11.2s |
| 8 | 1.000 / 0.000 / 0.000 / 4.8s | 0.999 / 0.001 / 0.011 / 4.8s | 0.984 / 0.000 / 0.000 / 16.1s | 0.932 / 0.068 / 0.321 / 12.0s |
| 16 | 0.842 / 0.158 / 1.793 / 5.0s | 0.985 / 0.015 / 0.148 / 5.3s | 0.966 / 0.000 / 0.000 / 12.7s | 0.790 / 0.196 / 1.046 / 9.7s |
| 32 | 0.585 / 0.415 / 5.367 / 5.3s | 0.958 / 0.042 / 0.364 / 6.0s | 0.646 / 0.000 / 0.000 / 15.3s | 0.446 / 0.503 / 2.915 / 8.9s |
| 64 | 0.541 / 0.459 / 4.260 / 7.4s | 0.910 / 0.090 / 0.573 / 8.4s | 0.105 / 0.000 / 0.000 / 18.5s | 0.347 / 0.609 / 3.429 / 11.9s |

## 2026-11-29 — sweep: circle_swap, packet loss (N=8)
- Command: `python -m swarm_brain.eval.scaling --checkpoint runs/2026-11-29_01-09-59_m3_circle_swap_n8/checkpoints/latest.pt --task circle_swap --sweep loss --values 0,0.1,0.2,0.3,0.4,0.5 --num_drones 8 --num_envs 256 --device mps --name m4_loss_sweep --log docs/experiments.md`
- Git: 7b84669 (dirty); device mps; 256 episodes per point and method, seed 12345; outputs `runs/sweep_2026-11-29_01-29-55_m4_loss_sweep`; plot `runs/sweep_2026-11-29_01-29-55_m4_loss_sweep/loss.png`
- Cells: success / fraction of drones that collided / collisions per drone-minute / mean time to goal

| packet_loss | mappo (trained N=8) success / collided / coll/min / ttg | rvo success / collided / coll/min / ttg | apf success / collided / coll/min / ttg | boids success / collided / coll/min / ttg |
|---|---|---|---|---|
| 0 | 1.000 / 0.000 / 0.000 / 4.8s | 0.999 / 0.001 / 0.011 / 4.8s | 0.984 / 0.000 / 0.000 / 16.1s | 0.932 / 0.068 / 0.321 / 12.0s |
| 0.1 | 0.998 / 0.002 / 0.021 / 4.8s | 0.995 / 0.005 / 0.058 / 4.8s | 1.000 / 0.000 / 0.000 / 7.8s | 0.979 / 0.021 / 0.167 / 7.2s |
| 0.2 | 0.996 / 0.004 / 0.042 / 4.8s | 0.979 / 0.021 / 0.258 / 4.8s | 0.997 / 0.003 / 0.020 / 7.8s | 0.926 / 0.074 / 0.621 / 6.8s |
| 0.3 | 0.999 / 0.001 / 0.010 / 4.8s | 0.931 / 0.069 / 0.865 / 4.7s | 0.981 / 0.019 / 0.127 / 7.7s | 0.845 / 0.155 / 1.419 / 6.6s |
| 0.4 | 0.998 / 0.002 / 0.021 / 4.8s | 0.830 / 0.170 / 2.292 / 4.7s | 0.919 / 0.081 / 0.586 / 7.6s | 0.653 / 0.347 / 3.865 / 6.1s |
| 0.5 | 0.997 / 0.003 / 0.032 / 4.8s | 0.694 / 0.306 / 4.538 / 4.6s | 0.803 / 0.197 / 1.638 / 7.2s | 0.419 / 0.581 / 8.586 / 5.6s |

### 2026-11-29 — M4 interpretation (checkpoint `runs/2026-11-29_01-09-59_m3_circle_swap_n8`, trained at N=8 with no packet loss)
Plots: `docs/figures/m4_n_sweep.png`, `docs/figures/m4_loss_sweep.png`.

**Swarm size: does not generalize past N=8.** The policy matches RVO at N=4 and N=8 (success 1.000).
- N=16: 16% of drones collide (1.8 collisions per drone-minute).
- N=32 and 64: more than 40% collide, so the research bet fails as trained.
- RVO degrades gracefully: 0.91 success at N=64.
- APF never collides but deadlocks in dense swarms: 0.10 success at N=64, with episodes timing out.
- Caveat on the comparison: at N=64 the circle radius is forced up to 3.06 m, so the geometry also changes.
  But N=16 and N=32 use the same 1–3 m radius range as training, and the policy already fails there.

**Packet loss: robust at N=8.** Success stays at 0.996 or higher from 0 to 50% loss, even though training used
no loss. RVO falls from 0.999 to 0.694 and boids from 0.93 to 0.42 at 50% loss.

**Why the loss robustness? A no-comms ablation** (N=8, 256 episodes; one-off check, not a script):

| comm | success | collided | min sep p05 |
|---|---|---|---|
| normal | 1.000 | 0.000 | 0.175 m |
| 90% loss | 0.917 | 0.083 | 0.097 m |
| 100% loss (no neighbour info at all) | 0.755 | 0.245 | 0.091 m |

At N=16 the same three rows give 0.842, 0.739 and 0.579.

So about three quarters of the N=8 success comes from a learned open-loop convention. Drones fan out
vertically (mean max |Δz| = 0.64 m) and laterally (mean max sideways deviation = 1.3 m, with no left/right
preference: 52% left). Neighbour messages close the remaining gap, and with the default select-among-received
sensor even a few received messages are enough. That convention runs out of room as the swarm gets denser,
which fits the collapse at N ≥ 16.

**Possible next steps.** These change the training setup; nothing has been run.
1. Train on randomized N (for example 4–32) or randomized circle radius, so the policy sees dense traffic.
2. Train with packet loss and observation noise, so it relies on perception rather than conventions.
3. Turn on the safety-ellipsoid near-miss penalty.
4. Train more seeds at N=8 to check that this failure is systematic.

## 2026-11-30 — sweep: circle_swap, N
- Command: `python -m swarm_brain.eval.scaling --checkpoint runs/2026-11-30_21-40-19_exp_circle_swap_randn_4_32/checkpoints/latest.pt --task circle_swap --sweep n --values 4,8,16,32,64 --num_envs 256 --baselines rvo --device mps --name randn_n_sweep --log docs/experiments.md`
- Git: 60103d9 (dirty); device mps; 256 episodes per point and method, seed 12345; outputs `runs/sweep_2026-11-30_21-51-44_randn_n_sweep`; plot `runs/sweep_2026-11-30_21-51-44_randn_n_sweep/n.png`
- Cells: success / fraction of drones that collided / collisions per drone-minute / mean time to goal

| num_drones | mappo (trained N=4-32) success / collided / coll/min / ttg | rvo success / collided / coll/min / ttg |
|---|---|---|
| 4 | 0.976 / 0.024 / 0.267 / 5.1s | 1.000 / 0.000 / 0.000 / 4.5s |
| 8 | 0.954 / 0.046 / 0.482 / 5.1s | 0.999 / 0.001 / 0.011 / 4.8s |
| 16 | 0.948 / 0.052 / 0.534 / 5.1s | 0.985 / 0.015 / 0.148 / 5.3s |
| 32 | 0.859 / 0.141 / 1.418 / 5.3s | 0.958 / 0.042 / 0.364 / 6.0s |
| 64 | 0.684 / 0.316 / 2.427 / 7.6s | 0.910 / 0.090 / 0.573 / 8.4s |

## 2026-11-30 — sweep: circle_swap, packet loss (N=8)
- Command: `python -m swarm_brain.eval.scaling --checkpoint runs/2026-11-30_21-40-19_exp_circle_swap_randn_4_32/checkpoints/latest.pt --task circle_swap --sweep loss --values 0,0.1,0.2,0.3,0.4,0.5 --num_drones 8 --num_envs 256 --baselines rvo --device mps --name randn_loss_sweep --log docs/experiments.md`
- Git: 60103d9 (dirty); device mps; 256 episodes per point and method, seed 12345; outputs `runs/sweep_2026-11-30_21-53-16_randn_loss_sweep`; plot `runs/sweep_2026-11-30_21-53-16_randn_loss_sweep/loss.png`
- Cells: success / fraction of drones that collided / collisions per drone-minute / mean time to goal

| packet_loss | mappo (trained N=4-32) success / collided / coll/min / ttg | rvo success / collided / coll/min / ttg |
|---|---|---|
| 0 | 0.954 / 0.046 / 0.482 / 5.1s | 0.999 / 0.001 / 0.011 / 4.8s |
| 0.1 | 0.954 / 0.046 / 0.477 / 5.1s | 0.995 / 0.005 / 0.058 / 4.8s |
| 0.2 | 0.951 / 0.049 / 0.515 / 5.1s | 0.979 / 0.021 / 0.258 / 4.8s |
| 0.3 | 0.951 / 0.049 / 0.516 / 5.1s | 0.931 / 0.069 / 0.865 / 4.7s |
| 0.4 | 0.960 / 0.040 / 0.417 / 5.1s | 0.830 / 0.170 / 2.292 / 4.7s |
| 0.5 | 0.956 / 0.044 / 0.465 / 5.1s | 0.694 / 0.306 / 4.538 / 4.6s |

## 2026-11-30 — sweep: circle_swap, packet loss (N=32)
- Command: `python -m swarm_brain.eval.scaling --checkpoint runs/2026-11-30_21-40-19_exp_circle_swap_randn_4_32/checkpoints/latest.pt --task circle_swap --sweep loss --values 0,0.3,0.5 --num_drones 32 --num_envs 256 --baselines  --device mps --name randn_loss_sweep_n32 --log docs/experiments.md`
- Git: 60103d9 (dirty); device mps; 256 episodes per point and method, seed 12345; outputs `runs/sweep_2026-11-30_21-53-58_randn_loss_sweep_n32`; plot `runs/sweep_2026-11-30_21-53-58_randn_loss_sweep_n32/loss.png`
- Cells: success / fraction of drones that collided / collisions per drone-minute / mean time to goal

| packet_loss | mappo (trained N=4-32) success / collided / coll/min / ttg |
|---|---|
| 0 | 0.859 / 0.141 / 1.418 / 5.3s |
| 0.3 | 0.855 / 0.145 / 1.466 / 5.3s |
| 0.5 | 0.842 / 0.158 / 1.620 / 5.3s |

### 2026-11-30 — Randomized-N training: interpretation
Training run `runs/2026-11-30_21-40-19_exp_circle_swap_randn_4_32`:
- Command: `python scripts/train.py name=exp_circle_swap_randn_4_32 device=mps task=circle_swap env.num_envs=64 env.num_drones=32 "task.active_drones=[4,32]" algo.total_agent_steps=30000000 logging.log_interval=10`
- Each world has 32 drone slots; each episode activates `n ~ U{4..32}` of them, and the rest are inactive
  (not alive). The 30M budget counts slot-steps, so the policy got about 18M agent-steps of real experience.
  Seed 0, MPS, 668 s.
- Training success was 0.53 / 0.76 / 0.94 at 6M / 16M / 30M slot-steps and **still rising when the LR schedule
  reached zero**, so the run is under-trained.

Success on circle_swap: same seed (12345), 256 episodes per point, identical episodes for every method.

| N | MAPPO trained N=8 | MAPPO trained N=4–32 | RVO | APF |
|---|---|---|---|---|
| 4 | 1.000 | 0.976 | 1.000 | 1.000 |
| 8 | 1.000 | 0.954 | 0.999 | 0.984 |
| 16 | 0.842 | **0.948** | 0.985 | 0.966 |
| 32 | 0.585 | **0.859** | 0.958 | 0.646 |
| 64 (never trained) | 0.541 | **0.684** | 0.910 | 0.105 |

Plot: `docs/figures/exp_randn_vs_fixed_n.png`.

- Randomized N fixes most of the large-N collapse: +0.11 at N=16, +0.27 at N=32, and +0.14 at N=64, which is
  outside the training range.
- It costs about 0.03–0.05 at N=4–8, where the N=8 specialist is perfect. The collisions per drone-minute
  show the same trade-off.
- It still trails RVO at every N. The gap is 0.10 at N=32 and 0.23 at N=64.
- Packet-loss robustness is kept. At N=8, success stays between 0.951 and 0.960 from 0 to 50% loss. At N=32 it
  goes 0.859, 0.855, 0.842 at 0, 30 and 50% loss. Plot: `docs/figures/exp_randn_loss_sweep.png`.
- Caveats: one seed, under-trained, and the budget is about the same as the N=8 run in slot-steps but smaller
  in real agent-steps.
- Cheap next steps:
  1. Train 2–3× longer.
  2. Weight the N distribution toward small N, or mix in fixed N=8 worlds, to recover small-N performance.
  3. Turn on the near-miss penalty.

## 2026-11-30 — sweep: circle_swap, N
- Command: `python -m swarm_brain.eval.scaling --checkpoint runs/2026-11-30_21-56-19_exp_circle_swap_randn_4_32_90m/checkpoints/latest.pt --task circle_swap --sweep n --values 4,8,16,32,64 --num_envs 256 --baselines  --device mps --name randn90_n_sweep --log docs/experiments.md`
- Git: cfcb332 (dirty); device mps; 256 episodes per point and method, seed 12345; outputs `runs/sweep_2026-11-30_22-30-08_randn90_n_sweep`; plot `runs/sweep_2026-11-30_22-30-08_randn90_n_sweep/n.png`
- Cells: success / fraction of drones that collided / collisions per drone-minute / mean time to goal

| num_drones | mappo (trained N=4-32) success / collided / coll/min / ttg |
|---|---|
| 4 | 0.998 / 0.002 / 0.022 / 5.0s |
| 8 | 0.989 / 0.011 / 0.125 / 4.9s |
| 16 | 0.997 / 0.003 / 0.032 / 4.9s |
| 32 | 0.984 / 0.016 / 0.164 / 5.1s |
| 64 | 0.795 / 0.205 / 1.675 / 7.4s |

## 2026-11-30 — sweep: circle_swap, packet loss (N=8)
- Command: `python -m swarm_brain.eval.scaling --checkpoint runs/2026-11-30_21-56-19_exp_circle_swap_randn_4_32_90m/checkpoints/latest.pt --task circle_swap --sweep loss --values 0,0.1,0.2,0.3,0.4,0.5 --num_drones 8 --num_envs 256 --baselines  --device mps --name randn90_loss_n8 --log docs/experiments.md`
- Git: cfcb332 (dirty); device mps; 256 episodes per point and method, seed 12345; outputs `runs/sweep_2026-11-30_22-30-26_randn90_loss_n8`; plot `runs/sweep_2026-11-30_22-30-26_randn90_loss_n8/loss.png`
- Cells: success / fraction of drones that collided / collisions per drone-minute / mean time to goal

| packet_loss | mappo (trained N=4-32) success / collided / coll/min / ttg |
|---|---|
| 0 | 0.989 / 0.011 / 0.125 / 4.9s |
| 0.1 | 0.988 / 0.012 / 0.135 / 4.9s |
| 0.2 | 0.994 / 0.006 / 0.070 / 4.9s |
| 0.3 | 0.993 / 0.007 / 0.081 / 4.9s |
| 0.4 | 0.992 / 0.008 / 0.092 / 4.9s |
| 0.5 | 0.995 / 0.005 / 0.054 / 5.0s |

## 2026-11-30 — sweep: circle_swap, packet loss (N=32)
- Command: `python -m swarm_brain.eval.scaling --checkpoint runs/2026-11-30_21-56-19_exp_circle_swap_randn_4_32_90m/checkpoints/latest.pt --task circle_swap --sweep loss --values 0,0.3,0.5 --num_drones 32 --num_envs 256 --baselines  --device mps --name randn90_loss_n32 --log docs/experiments.md`
- Git: cfcb332 (dirty); device mps; 256 episodes per point and method, seed 12345; outputs `runs/sweep_2026-11-30_22-30-37_randn90_loss_n32`; plot `runs/sweep_2026-11-30_22-30-37_randn90_loss_n32/loss.png`
- Cells: success / fraction of drones that collided / collisions per drone-minute / mean time to goal

| packet_loss | mappo (trained N=4-32) success / collided / coll/min / ttg |
|---|---|
| 0 | 0.984 / 0.016 / 0.164 / 5.1s |
| 0.3 | 0.972 / 0.028 / 0.302 / 5.1s |
| 0.5 | 0.923 / 0.077 / 0.836 / 5.1s |

## 2026-11-30 — sweep: circle_swap, packet loss (N=32)
- Command: `python -m swarm_brain.eval.scaling --task circle_swap --sweep loss --values 0,0.3,0.5 --num_drones 32 --num_envs 256 --baselines rvo --device mps --name rvo_loss_n32 --log docs/experiments.md`
- Git: cfcb332 (dirty); device mps; 256 episodes per point and method, seed 12345; outputs `runs/sweep_2026-11-30_22-30-59_rvo_loss_n32`; plot `runs/sweep_2026-11-30_22-30-59_rvo_loss_n32/loss.png`
- Cells: success / fraction of drones that collided / collisions per drone-minute / mean time to goal

| packet_loss | rvo success / collided / coll/min / ttg |
|---|---|
| 0 | 0.958 / 0.042 / 0.364 / 6.0s |
| 0.3 | 0.728 / 0.272 / 2.965 / 5.7s |
| 0.5 | 0.508 / 0.492 / 6.798 / 5.4s |

### 2026-11-30 — Randomized-N training, 3× longer (90M slot-steps): interpretation
Training run `runs/2026-11-30_21-56-19_exp_circle_swap_randn_4_32_90m`. Same command as the 30M run except
`algo.total_agent_steps=90000000` and `logging.log_interval=20`, so the linear LR decay is 3× slower too. Seed 0,
MPS, 2015 s, about 43k slot-steps/s. Training success was 0.93 at 14M, 0.96 at 54M and 0.98–0.99 from 67M on.

Success / collisions per drone-minute on circle_swap: seed 12345, 256 identical episodes per point.

| N | MAPPO N=8, 30M | MAPPO N=4–32, 30M | **MAPPO N=4–32, 90M** | RVO | APF |
|---|---|---|---|---|---|
| 4 | 1.000 / 0.00 | 0.976 / 0.27 | **0.998 / 0.02** | 1.000 / 0.00 | 1.000 / 0.00 |
| 8 | 1.000 / 0.00 | 0.954 / 0.48 | **0.989 / 0.12** | 0.999 / 0.01 | 0.984 / 0.00 |
| 16 | 0.842 / 1.79 | 0.948 / 0.53 | **0.997 / 0.03** | 0.985 / 0.15 | 0.966 / 0.00 |
| 32 | 0.585 / 5.37 | 0.859 / 1.42 | **0.984 / 0.16** | 0.958 / 0.36 | 0.646 / 0.00 |
| 64 (never trained) | 0.541 / 4.26 | 0.684 / 2.43 | **0.795 / 1.67** | 0.910 / 0.57 | 0.105 / 0.00 |

Packet loss, success (0 / 30 / 50% loss):

| | N=8 | N=32 |
|---|---|---|
| MAPPO N=4–32, 90M | 0.989 / 0.993 / 0.995 | 0.984 / 0.972 / 0.923 |
| RVO | 0.999 / 0.931 / 0.694 | 0.958 / 0.728 / 0.508 |

Plots: `docs/figures/exp_randn_vs_fixed_n.png` (all policies) and `docs/figures/exp_randn90_loss_sweep.png`.

- **Inside the training range (N=4–32) the longer run has closed the gap.** It beats RVO at N=16 (0.997 vs
  0.985) and N=32 (0.984 vs 0.958), with fewer collisions per drone-minute. It is within about 0.01 of RVO at
  N=4–8. Most of the small-N regression from the 30M run is gone.
- **Under packet loss it is far ahead of RVO.** At N=32 and 50% loss: 0.923 vs 0.508.
- **N=64 (2× the largest training size) is still the weak point:** 0.795 vs RVO's 0.910. That is better than
  the 30M run (0.684). The N=64 circle is also forced to a larger radius than training ever saw.
- **Caveats:**
  - Single seed, so the ±0.01 differences at N=4–8 are within noise. More seeds are needed before claiming wins.
  - The RVO gains were tuned on circle_swap at N=8 and 32, but not tuned against loss.
  - Training range 4–32 means "train on 8, generalize to 4–64" is not what this run tests. It answers how far
    randomized-N training goes.
