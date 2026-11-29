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
