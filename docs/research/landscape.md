# Swarm Brain — Research Landscape (Phase 0)

Status: draft v1, 2026-11-28. Tags: **[V]** VERIFIED (link given), **[A]** ASSUMED (my judgment or memory, not checked), **[NV]** NEEDS VERIFICATION (a worker must check against source before we rely on it).

---

## 0. Verdict on the wedge (read this first)

**The gap as originally stated ("nobody joins LLM-commanded swarms with learned MARL coordination") is partly filled.** Language-conditioned decentralized MARL policies already exist:

| Work | What it does | Robots | Why it is not us |
|---|---|---|---|
| LGPF, IROS 2024 [V](https://omron-sinicx.github.io/language-guided-pattern-formation) | LLM turns a pattern description into robot coordinates; a CTDE MARL policy moves robots there while avoiding collisions | Ground swarm robots, sim + real | Policy is conditioned on target coordinates, not on the mission. Task is formation (goal-reaching), not search. |
| Morad, Shankar, Blumenkamp, Prorok 2024 [V](https://arxiv.org/html/2407.20164v1) | Policies conditioned directly on LLM embeddings of instructions, trained with offline RL from real data; generalizes to unseen commands on 5 real robots | Ground robots | **Closest mechanism to ours.** But navigation-to-goal, per-agent instructions, ground robots, no simulator. |
| ICCO, 2025 [V](https://arxiv.org/html/2503.12122v2) | Coordinator turns instruction vectors + global state into per-agent instructions; local QMIX agents act on them; beats an LLM with a task-aligned prompt | 3 Unitree Go1 (real demo), 2D sim | 2D resource collection; instructions are waypoints; training samples random instruction vectors without an LLM. |
| LG-HRL (SAR), arXiv Nov 2026 [V](https://arxiv.org/pdf/2611.13161) | LLM extracts features from commands; hierarchical RL picks team strategies for 2 UAV + 2 UGV in search-and-rescue | 2D grid sim only | Closest **task**. But 2D grid, Q-learning, no physics, no code found [NV], no held-out command protocol. Quality concerns: reference list padded with unrelated papers [V, same link]. Treat its numbers with caution. |
| LLM-MARL, 2025 [V](https://arxiv.org/pdf/2506.04251) | LLM subgoals + language-conditioned PPO loss | Games (GRF, SMAC, MAgent) | No robots. |

LLM-plans-classical-executes work, confirming the other thread:
- Swarm-GPT: LLM outputs waypoints; a trajectory planner makes them safe and feasible [V](https://arxiv.org/pdf/2503.03800).
- "Say the Mission, Execute the Swarm" (May 2026): agent-enhanced LLM framework for UAV swarm control from natural-language missions [V](https://www.alphaxiv.org/abs/2605.03788).
- TACOS [V](https://arxiv.org/html/2510.01869v2), UAVgent (CMU, 2026: LLM supervisor plus conventional distributed control with robustness guarantees) [V](https://arxiv.org/html/2602.13212), AeroWeaver (2026: LLM agents bound to UAVs, skill reuse) [V](https://arxiv.org/pdf/2609.18520).
- Agents Trainer (IEEE T-ASE 2026) uses LLM agents to *automate MARL training* (rewards, configs) for drone swarms. That is a different axis: language configures training, it does not condition the policy [V](https://research.buaa.edu.cn/en/publications/agents-trainer-automatically-training-multi-agent-reinforcement-l/).
- CoordField: not checked [NV].

### What is still open (the nearest defensible angle)

All of the following together. I found no paper that does all four [A: searched about 8 queries, not exhaustive]:
1. **Quadrotors with real dynamics, plus a sim-to-real path.** Every language-conditioned MARL paper above uses ground robots or 2D grids.
2. **An information-gathering task (search or coverage), not goal-reaching.** In search, language must change *how the team explores*: priority regions, exclusion zones, "check the shelves first", "keep two drones near the door". Formation and navigation papers condition on where to go; search conditions on where to look.
3. **A rigorous held-out-command evaluation against a strong LLM-plus-classical-planner baseline**, with seeds and confidence intervals. ICCO compares to a prompted LLM; LG-HRL has no frozen splits.
4. **Robustness to losing 1 of N drones mid-mission.**

**Proposed reframed research question:** *Given the same structured mission spec from an LLM, does a decentralized MARL search policy conditioned on that spec beat a classical planner parameterized by it (frontier or Voronoi coverage), on held-out commands and under drone dropout?*

### Biggest risk (say it now, not in month 3)

For search in a known, empty room, **a good LLM plus Voronoi or lawnmower coverage baseline may simply win** [A]. Classical coverage is near-optimal in open rooms. The learned policy's advantage should show up in:
- soft priorities and priors from language,
- partial observability and limited communication,
- dropout recovery without replanning,
- clutter and occlusion.

M1 must include environments with those properties, or we will measure nothing interesting. If the baseline wins everywhere, that is still a publishable negative result, but a weaker demo.

### Design consequence

If the intent layer emits a structured spec, the policy is really **spec-conditioned**, not language-conditioned. That is fine and cleaner: the planner baseline receives the identical spec, so the comparison isolates *learned vs hand-coded coordination*.

A second ablation is policy conditioned on a raw sentence embedding (Morad-style) instead of the parsed spec. That tests whether parsing helps on held-out phrasings.

---

## 1. Simulators

| | Crazyflow | gym-pybullet-drones | MuJoCo-Drones-Gym | QuadSwarm | OmniDrones | Crazyswarm2 sim / CrazySim |
|---|---|---|---|---|---|---|
| Engine | JAX (+ optional MuJoCo backend) [V](https://utiasdsl.github.io/swarm_GPT/crazyflow) | PyBullet, CPU | MuJoCo | Custom Python, CPU | Isaac Sim | Firmware SIL / Gazebo |
| Multi-agent | Many drones per world, many worlds in parallel [V](https://pypi.org/project/crazyflow/) | Yes, plus RLlib MultiAgentEnv on older branch [V](https://github.com/whaozhai/gym-pybullet-drones) | PettingZoo ParallelEnv [V](https://arxiv.org/html/2606.08039) | Yes, IPPO via Sample Factory [V](https://imrclab.github.io/workshop-uav-sims-icra2023/papers/RS4UAVs_poster_16.pdf) | Yes, incl. formation tasks [V](https://docsearch.algolia.com/mcp/docs/repo/btx0424/omnidrones) | Yes, ROS 2 topics [V](https://imrclab.github.io/crazyswarm2/overview.html) |
| GPU vectorization | Yes; close to 100M steps/s with 1M parallel envs on GPU [V](https://github.com/learnsyslab/crazyflow) | No (CPU; ~20 kHz physics with 80 drones × 4 envs) [V](https://github.com/khlaifiabilel/Reinforcement-Learning-of-Quadrotor-Control) | Unclear whether MJX path exists [NV] | No; ~62k samples/s, 8 drones, 16-core CPU [V](https://ar5iv.labs.arxiv.org/html/2306.09537) | Yes | No |
| Aero effects | Analytical, sys-ID'd and MuJoCo models; downwash [NV] | Drag, downwash, ground effect [V](https://github.com/whaozhai/gym-pybullet-drones) | Ground effect, blade drag, downwash [V](https://arxiv.org/html/2606.08039) | Motor lag, domain randomization [V](https://ar5iv.labs.arxiv.org/html/2306.09537) | Yes | Some aerodynamics in sim backend [V](https://docsearch.algolia.com/mcp/docs/repo/imrclab/crazyswarm2) |
| Crazyflie model | Identified models fitted to real Crazyflie 2.x flight data [V](https://docsearch.algolia.com/mcp/docs/repo/learnsyslab/crazyflow) | CF2.x default model [V](https://utiasdsl.github.io/gym-pybullet-drones) | CF 2.x | CF 2.x | 4 drone models [NV which] | Actual firmware |
| Control interface | state (pos/vel/yaw), attitude, per-motor thrust [V](https://utiasdsl.github.io/swarm_GPT/crazyflow) | PID pos/vel, RL actions | Selectable | Per-rotor thrust | 4 control modes | Setpoints via ROS 2 |
| Runs on Apple Silicon Mac | Yes via conda (pip-only install has an open macOS issue) [V](https://pypi.org/project/crazyflow/) | Yes, tested on Apple Silicon/macOS 26 [V](https://github.com/learnsyslab/gym-pybullet-drones) | [NV] | [A] likely (pure Python) | **No** (Linux + NVIDIA) | **No** (Ubuntu only) [V](https://imrclab.github.io/crazyswarm2/installation.html) |
| Sim-to-real record | Built for it; same lab as Swarm-GPT [V](https://arxiv.org/abs/2606.01478) | Widely used, IROS 2021 | New (2026) | **Strong**: zero-shot swarm transfer, up to 8 real CFs [V](https://arxiv.org/pdf/2309.13285) | Some | It is the real stack |
| Maintenance | Active (2026 paper) | Active | New | Research code [A] | **Author says hard to maintain any more** [V](https://github.com/btx0424/omnidrones) | Active, Jazzy packages 2025 [V](https://docs.ros.org/en/jazzy/p/crazyflie_sim/) |

**OmniDrones is out:** it is unmaintained and needs Isaac Sim.

### Key insight: M1 does not need quadrotor physics in the training loop

Our policy outputs **velocity setpoints** that the Crazyflie's onboard cascaded PID tracks. There is direct precedent: a nearest-neighbour RL policy trained on a modified double-integrator model sent velocity setpoints to the stock Crazyflie PID and worked on 2 to 6 real Crazyflies with Lighthouse positioning [V](https://arxiv.org/pdf/2104.14912). So the coordination problem lives at the kinematic level.

**Recommendation (to become ADR-0001):** a three-tier simulator stack.

- **Tier 1, train M1 here:** a custom vectorized PyTorch env. Model it as 2.5D: fixed altitude, first-order velocity lag, acceleration limit, latency and noise, sensor footprint, occupancy-grid belief. Write it VMAS-style or as a VMAS scenario so BenchMARL works out of the box [V](https://www.Github.com/proroklab/VectorizedMultiAgentSimulator). It runs on Mac CPU or MPS and on a CUDA box. This keeps env throughput high and iteration fast.
- **Tier 2, validation gate before hardware:** **Crazyflow** with identified CF dynamics + the `state` (velocity) control mode. Re-evaluate the frozen eval set here. The check is that metric drop vs Tier 1 stays under a threshold to be set in eval-protocol.
- **Tier 3, pre-flight:** firmware SIL (Crazyswarm2 `sim` backend or CrazySim [V](https://github.com/SOARLabOSU/CrazySim)) driven through the exact sim/real bridge interface. Needs Ubuntu.

gym-pybullet-drones stays as a fallback for Tier 2 if Crazyflow on Mac is painful.

---

## 2. MARL algorithms and libraries

**Algorithms**
- **MAPPO/IPPO** are the right defaults. Both are in BenchMARL [V](https://arxiv.org/html/2312.01472v2). IPPO is what the strongest quadrotor sim-to-real swarm work used (QuadSwarm via Sample Factory) [V](https://imrclab.github.io/workshop-uav-sims-icra2023/papers/RS4UAVs_poster_16.pdf).
- **Attention over K nearest neighbours:** it is permutation-invariant, handles variable N (needed for dropout), and has been deployed onboard a Crazyflie 2.1 [V](https://arxiv.org/html/2309.13285v2).
- **CTDE:** a centralized critic sees the global map and all drones in training only. Execution is decentralized.
- **Learned communication:** defer. Start with fixed, compact messages (own pose + a compressed local belief), then ablate. Learned comms adds a research axis we do not need for M1 [A].
- **Mission conditioning:** encode the spec as an embedding concatenated or FiLM-ed into the actor; the critic gets it too. ICCO's mutual-information consistency term is an optional later idea [V](https://arxiv.org/html/2503.12122v2).

**Libraries**
- **BenchMARL (TorchRL backend):** standardized configs, seeds, statistically rigorous reporting, vectorized-env support, about 90% test coverage, maintained with TorchRL [V](https://arxiv.org/html/2312.01472v2). **Recommended.**
- **Sample Factory:** proven for quadrotor IPPO, very fast async training. Keep it as the plan B if BenchMARL throughput disappoints [A].
- **RLlib:** heavyweight. Not evaluated [NV]; I do not recommend it for a solo project [A].
- **JaxMARL / pure-JAX PPO:** would pair with Crazyflow in Tier 2 training if we ever train on dynamics [NV].

**What transfers from your GRPO work**
- PPO-style clipped objective, advantage normalization, entropy/KL control, and debugging reward hacking: all directly reusable.
- Group-relative thinking: GRPO's group baseline is a cousin of counterfactual or team baselines in MARL credit assignment [A].
- Eval discipline from held-out GSM8K maps to held-out commands.

**What does not transfer**
- GRPO drops the value function; **MAPPO lives or dies by the centralized critic** (value normalization, GAE λ).
- Continuous Gaussian actions instead of token sampling.
- Recurrence or memory for partial observability.
- Non-stationarity from co-learning agents.
- The bottleneck is **environment throughput**, not model forward passes. Policies are tiny (~100k–1M params) [A].

**Compute estimate [A, to be measured in the first worker task]:** 10–50M agent-steps per run for a 3–5 drone search task. With 5 seeds × 3 methods (ours, unconditioned MARL, ablation) = 15 runs. On a vectorized Tier-1 env:
- roughly 1–4 h per run on a CUDA GPU, so **15–60 GPU-hours for M1 core results**;
- about 3–5× slower on the M-series Mac CPU/MPS.

The LLM+planner baseline needs no training, only LLM API calls: about 300 held-out commands × a few cents ≈ under $20.

---

## 3. Communication architecture (summary; details in docs/comms.md later)

- **Radio facts:**
  - The Crazyflie P2P API broadcasts packets of at most 60 bytes on the same channel as the radio link [V](https://bitcraze.io/documentation/repository/crazyflie-firmware/master/functional-areas/p2p_api).
  - Bitcraze stress-tested relaying a broadcast through 10 Crazyflies in 10–20 ms [V](https://www.bitcraze.io/2019/10/app-layer-and-p2p-communication/).
  - P2P is still marked "in development" [V, same doc].
  - When using a Crazyradio alongside P2P you must rate-limit the radio, or it starves P2P air time [V, same doc].
- **Capacity:** one group runs 20–25 Crazyflies per Crazyradio, with modified radio firmware handling ~1000 msgs/s and about 5% packet loss in their setup [V](https://dynamicswarms.github.io/ds-crazyflies/crazyflie.html). For 5 drones, state at 20 Hz + setpoints at 10 Hz ≈ 150 msgs/s: well within budget [A on stock firmware numbers, NV].
- **Recommended staging [A]:**
  - *M2 (first real flights):* LLM on laptop. Policy for all drones runs **on the ground station**, but each drone's action is computed only from that drone's own local observation + simulated-range neighbour messages. This keeps execution "decentralized in information" while avoiding onboard deployment risk. Velocity setpoints go out at 10 Hz.
  - *Later:* move the policy onboard (proven feasible [V](https://arxiv.org/html/2309.13285v2)) and switch neighbour messages to P2P.
- **Packet loss:** train with message dropout (10–30%) and latency jitter in Tier 1, so the policy never assumes perfect comms. A setpoint watchdog onboard handles the rest (see safety).

## 4. Safety (summary; details in docs/safety.md later)

Layers, outermost first:
1. **Physical:** net or enclosed room, prop guards (5 included with CF 2.1 Brushless [V](https://robotshop.com/products/bitcraze-crazyflie-21-brushless)), safety glasses, no people inside the flight volume.
2. **Kill switch:** a hardware-button or keyboard e-stop on the ground station that sends a stop to all drones. Crazyswarm2 and cflib both expose emergency stop [NV exact API names].
3. **Onboard failsafe:** the firmware's commander watchdog cuts motors or lands if setpoints stop arriving [NV timeout values in current firmware].
4. **Safety shield (ours):** geofence clamp, minimum separation via a velocity filter (e.g., an ORCA or CBF-style filter), and a battery threshold that forces return-and-land. It runs after the policy and before the radio, and logs every override.
5. **Procedure:** checklist, a single-drone hover test before every session, and a fixed max session length set by battery (~10 min brushless).

---

## 5. Open items for workers

- [NV] Does Crazyflow model inter-drone downwash? Does MuJoCo-Drones-Gym support MJX?
- [NV] Current Crazyflie firmware: commander watchdog timeouts, supervisor and emergency-stop behaviour.
- [NV] CoordField details; a broader search for "language-conditioned coverage/exploration MARL" in 2025–26 venues (CoRL, ICRA, RA-L).
- [NV] Whether LG-HRL has released code.
