# Swarm Brain: Architecture

Status: M4, 2026-11-29. Section 10 proposals were approved with M0; their implementation status is noted there.

## 1. Goal in one paragraph

One small actor network is shared by every drone. Each drone feeds it only local information (own state,
up to K nearest neighbours heard over a lossy radio, M nearest obstacles) and gets back a desired velocity.
A low-level controller turns that into motion. Training uses MAPPO with a centralized critic that sees all
drones. The research bet: train at N = 8, then run unchanged at N = 4..64 and under 0..50% packet loss.

## 2. Data flow

```
                 ┌──────────────────────── SwarmEnv (envs/swarm_env.py) ─────────────────────────┐
 actions         │                                                                                │
 [E,N,3] in      │  scale by v_max      ┌──────────── SwarmSim.step (sim/core.py) ──────────┐      │
 [-1,1]  ───────►│  v_cmd [E,N,3] ────► │ repeat `decimation` (5) physics substeps, dt=0.01: │      │
                 │                      │   u   = controller(state, v_cmd)   control/        │      │
                 │                      │   f_w = wind.step()               sim/world.py     │      │
                 │                      │   state = dynamics.step(state,u,f_w,dt) sim/dynamics│     │
                 │                      │   collisions |= detect(state, world) sim/collision  │     │
                 │                      └────────────────────────────────────────────────────┘     │
                 │  comm.step(state)          -> received mask [E,N,N], delayed neighbour states   │
                 │  sensors.observe(...)      -> K-nearest neighbours, M-nearest obstacles, masks  │
                 │  task.reward / task.done   -> rewards [E,N], dones [E,N] / [E]                  │
                 │  auto-reset finished worlds via sim.reset(env_mask), task.reset(env_mask)       │
                 └──────────────► obs dict (actor, local) + state (critic, global), rewards, dones, info
```

Policy rate 20 Hz (decimation 5 x 0.01 s). Everything inside the box is batched tensor ops over `[E, N]`.

## 3. Tensor conventions

| Symbol | Meaning | Default |
|---|---|---|
| E | parallel worlds | 2048 |
| N | drones per world (fixed within a SwarmSim instance; variable across instances) | 8 |
| K | max neighbours observed | config, e.g. 6 |
| M | max obstacles observed | config, e.g. 4 |
| O | obstacle slots per world (padded, masked) | config |
| T | rollout length (policy steps) | 32 |

- Shapes in docstrings: `pos: [E, N, 3] float32`. Batch-first, drones second, features last.
- dtype float32 on every device; masks are `bool`, `True` = valid / alive / received.
- One `torch.Generator` per SwarmSim on the sim device. CPU runs are bit-reproducible under a seed; CUDA
  is reproducible up to known non-deterministic kernels (documented, not tested).

## 4. Module responsibilities and interfaces

### sim/
- **`core.py` — `SwarmSim`**: owns `SimState` (a dataclass of tensors: `pos, vel [E,N,3]`, `alive [E,N]`,
  `collided [E,N]` flags by type, world params). `step(v_cmd [E,N,3])` runs `decimation` substeps.
  `reset(env_mask [E] bool)` re-samples only masked worlds (positions come from the Task).
- **`dynamics/pointmass.py`**: 3D double integrator with linear drag,
  `v' = v + dt * (u + f_wind/m - c_drag * v)`, `p' = p + dt * v'` (semi-implicit Euler). Input `u` is a
  commanded acceleration `[E,N,3]`. Gravity is assumed compensated by the (virtual) thrust controller.
- **`world.py`**: arena bounds `[x,y,z]_min/max`, ground plane z = 0, cylindrical obstacles
  `[E,O,{x,y,radius}]` + validity mask `[E,O]` (vertical, from ground to ceiling), OU wind
  `dF = theta(mu - F)dt + sigma sqrt(dt) xi` per world `[E,3]`, off by default.
- **`collision.py`**: pure functions over tensors. Drone–drone via pairwise distance `[E,N,N]` against
  `2 * radius`; drone–obstacle via horizontal distance to cylinder axis against `r_obs + radius`;
  ground `z < radius`; out-of-bounds. Returns per-drone bool flags per type. Config chooses whether a
  collision kills that drone (`alive = False`, frozen, excluded from neighbours and the loss) or ends the
  episode for the whole world.
- **`sensors.py`**: K nearest neighbours via `torch.cdist`-style distance matrix + `topk(largest=False)`;
  self and dead drones excluded via `+inf` distances; padding when `N - 1 < K`; Gaussian noise; masks.
  M nearest obstacles the same way (relative xy offset + radius, masked).

### comm/
- **`network.py`**: per policy step, message `i -> j` is received iff `dist_ij <= comm_radius` and an
  independent Bernoulli(1 - p_loss) draw succeeds. Fixed latency of L policy steps via a ring buffer of
  broadcast states `[L+1, E, N, 6]`; receivers see the sender's state from L steps ago. Output: received
  mask `[E,N,N]` and the (delayed) neighbour state tensor.

### control/
- **`velocity_tracker.py`**: first-order lag toward `v_cmd` with time constant `tau`, acceleration limit
  `a_max` (norm-clipped) and velocity limit `v_max`. Output: commanded acceleration `u [E,N,3]`.
- **Vehicle interface (kept stable for the quadrotor):** the sim only ever calls
  `vehicle.step(state, v_cmd, disturbance, dt) -> state`. A vehicle = controller + dynamics pair. The
  point-mass pair is `VelocityTracker + PointMass`; later `CascadedPID + Quadrotor6DoF` (motor lag) slots in
  behind the same call. The actor never sees anything vehicle-specific.

### tasks/
- **`base.py` — `Task`**: `reset(sim, env_mask) -> initial pos/goals`, `reward(sim, actions, prev) -> [E,N]`,
  `done(sim) -> drone_done [E,N], env_done [E]`, `extra_obs(sim) -> dict` (goal offset now; a mission
  spec embedding later, which is where language/spec conditioning would plug in).
- **`goal_reach.py`**: random goal per drone. Reward = progress (decrease in goal distance) + reach bonus
  − collision penalty − action-smoothness penalty `||a_t − a_{t−1}||²`. Coefficients in config.
- **`circle_swap.py`**: N drones evenly on a circle (random radius and height within ranges); goal is the
  antipodal point. Same reward terms. Main collision-avoidance benchmark.

### envs/
- **`swarm_env.py` — `SwarmEnv`**: `reset() -> obs`; `step(actions [E,N,3]) -> obs, rewards [E,N],
  dones [E,N], info`. Auto-resets finished worlds in place and reports `info["final_*"]` (episode return,
  length, success, collisions) for logging. `obs` is a dict:
  - `self: [E,N,D_self]`, `neighbours: [E,N,K,6]` + `neighbour_mask: [E,N,K]`,
    `obstacles: [E,N,M,3]` + `obstacle_mask: [E,N,M]`, `alive: [E,N]`
  - `state` (critic only): per-drone global features `[E,N,D_state]` (absolute pos, vel, goal, alive).

### policy/
- **`encoders.py`**: self MLP, neighbour MLP, obstacle MLP; masked multi-head attention pooling with the
  self embedding as the query and neighbour/obstacle embeddings as keys/values. Fully-masked rows fall
  back to a zero context (no NaNs). Permutation-invariant over neighbours by construction; equivariant
  over drones because weights are shared and inputs are relative.
- **`actor.py`**: Gaussian with state-independent log-std → tanh squash (log-prob corrected) → action in
  `[-1,1]^3`; the env scales by `v_max`.
- **`critic.py`**: centralized; self-attention over all drones' global states (masked by `alive`), value
  per drone `[E,N]`. Handles any N. IPPO ablation swaps in a critic that reads local obs only.

### algos/
- **`mappo.py`**: PPO with parameter sharing. GAE (γ 0.99, λ 0.95), clip 0.2, 4 epochs, minibatches over
  flattened `[T·E·N]` (dead-drone samples masked out), value normalization (PopArt-free running mean/std),
  entropy bonus, grad-norm clipping, linear LR decay.
- **`rollout_buffer.py`**: preallocated on device, `[T, E, N, ...]`. Bootstrap on truncation vs termination
  handled separately (time-limit truncations bootstrap from V(s_T)).
- **`normalizers.py`**: running mean/std (Welford, batched) for obs and returns.

### baselines/, eval/, viz/, deploy/
- **baselines**: boids, APF, and ORCA (or a documented simpler velocity-obstacle variant) — all vectorized,
  all emit the same `[E,N,3]` normalized velocity actions so they share the eval path.
- **eval**: success rate, collisions per drone-minute, min-separation distribution, time-to-goal;
  `scaling.py` sweeps N and packet loss from one checkpoint.
- **viz**: `record.py` → `.npz`; `render_mp4.py` (matplotlib Agg); `replay_viewer/index.html` (three.js
  from cdnjs, loads a JSON trajectory, works from `file://` via a file picker).
- **deploy/export_onnx.py**: stub for Phase 4.

## 5. Observation (per drone, as in the brief)

| Field | Shape | Frame |
|---|---|---|
| own velocity | 3 | world |
| offset to goal | 3 | world, goal − own pos |
| neighbours: relative pos, relative vel | K × 6 + mask K | world, neighbour − self |
| obstacles: relative xy offset, radius | M × 3 + mask M | world |

Gaussian noise (config) on all continuous fields. See section 10 for proposed additions.

## 6. Configs (Hydra)

```
configs/config.yaml      defaults list, seed, device, run name, logging, hydra.run.dir = runs/${now}_${name}
configs/sim/pointmass.yaml   dt, decimation, radius, drag, tracker tau/a_max/v_max, bounds, obstacles, wind, collisions
configs/task/{goal_reach,circle_swap}.yaml   spawn/goal ranges, reward coefficients, episode length
configs/algo/{mappo,ippo}.yaml   PPO hyperparameters, critic type
configs/policy/attention.yaml    K, M, hidden sizes, heads
```
Comm settings live in `sim/pointmass.yaml` under `comm:` for now (one place for "what the world is").

## 7. Runs and reproducibility

`runs/<YYYY-mm-dd_HH-MM-SS>_<name>/` holds `config.yaml` (resolved), `git.txt` (hash + dirty flag + diff
stat), TensorBoard events, `checkpoints/`, `videos/`. `utils/seeding.py` seeds Python, NumPy, torch and
the sim generator from one integer.

## 8. Testing

CPU-only in CI. Required tests from the brief map to: `test_dynamics.py`, `test_reset_mask.py`,
`test_sensors.py`, `test_permutation.py`, `test_variable_n.py`, `test_collision.py`, `test_env_api.py`
(shapes, dtypes, determinism), `test_mappo_smoke.py`. Plus `test_imports.py` from M0.

## 9. Milestones

M0 scaffold & docs → M1 sim/comm/env + benchmark → M2 policy/MAPPO, reward climbs on goal_reach (CPU,
E=64, N=4) → M3 circle_swap, baselines, metrics, viz, eval table → M4 scaling (N = 4..64) and packet loss
(0–50%) evals. Stop and report after each.

## 10. Deviations from the brief (approved with M0)

Implementation status after M1:
- §10.1 and §10.2 are in the self observation: 16 dims = vel 3, goal offset 3, height 1, clipped face
  distances 6 (`sensors.wall_clip`), previous action 3.
- §10.3: `sensors.select_among_received: true` (default). `false` gives the brief's mask-after-topk; both tested.
- §10.4: `drone.safety_ellipsoid` (off by default) produces a `near_miss` flag. It is not a physical collision.
- §10.6: `controller.drag_feedforward: true`.
- §10.7: `comm.latency_steps` counts policy steps. Neighbour features are `delayed p_j − current p_i`.
- §10.8: dead drones are frozen with zero velocity. Comm, sensing and collisions all ignore them.
- §10.9: `planar` zeroes the z component of commands and wind.

Additional M1 choices:
- Speed limit: the tracker clips the commanded velocity's norm to `v_max`. Actions are in `[-1,1]^3` × `v_max`,
  so a diagonal action like (1,1,1) gets clipped to `v_max` instead of reaching `√3·v_max`.
- Collisions are checked every physics substep. A drone dies in the substep where it first collides.
- Spawns and goals come from a jittered grid with distinct cells, chosen by `topk` over random keys. This gives a
  guaranteed minimum separation at a fixed cost with no rejection loop, so auto-reset never needs a host sync.
  Cells blocked by obstacles rank last.
- Auto-reset is branch-free: masked `torch.where` runs every step, with no `.any()` sync.
- Placeholder goal_reach reward (M1 only): progress + collision penalty. The reach bonus and smoothness come in M2.
- Comm delivery is decided at send time, from distance at send time, and is delayed together with the state.

M2 choices:
- **Minibatching:** minibatches are drawn over world-steps `(t, e)` and carry all N drones. The brief says to
  flatten `[T·E·N]`. Both visit every drone sample exactly once per epoch, but the centralized critic has to
  see the whole swarm of a world-step to attend over it.
- **goal_reach reward** (full brief version): progress `d_prev − d` + reach bonus (paid once per drone per
  episode) + collision penalty + smoothness `−||a_t − a_{t−1}||²`. A drone that has reached its goal keeps
  flying. The world **terminates when every drone has reached its goal or died**; otherwise it is truncated at
  `episode_length`. The brief doesn't say when a goal_reach episode ends; this is my choice.
- **Truncation bootstrapping:** each step adds `γ·V(s_final)` to the reward of drones that are still alive in a
  truncated world, so `done` in GAE always means "no bootstrap". MAPPO evaluates the critic on
  `info["final_state"]`. IPPO needs a full pre-reset local observation, so the env computes one with
  `final_obs=True`, which peeks at the comm buffer without changing it.
- **Actor:** Gaussian over pre-squash `u` with a state-independent `log_std`, then `a = tanh(u)`. The buffer
  stores `u`, so log-probs are exact. The entropy bonus uses the Gaussian entropy, since the squashed
  distribution has no closed form.
- **Normalizers:** obs running mean/std per feature for `self`, `neighbours`, `obstacles` and `state`. Padded
  slots and dead drones are excluded. The stats live inside the actor and critic modules, so they are saved
  in checkpoints and ONNX exports. They are updated *after* each PPO update, so stored log-probs stay
  consistent. Value targets use a running mean/std, and the critic predicts normalized values.
- **Optimizers:** separate Adam optimizers for actor and critic, each with its own gradient-norm clipping. One
  backward pass on the summed losses; the two parameter sets are disjoint, so the gradients don't interact.
- **Sizes at defaults:** actor about 103k parameters; centralized critic about 1.12M (2 attention blocks of
  width 256). The critic is used only in training.

M3 choices:
- **circle_swap radius:** spawn points are evenly spaced, so neighbours sit `2R·sin(π/N)` apart. When that
  would fall below `spawn_min_separation` (0.3 m), R is raised to `R_min(N)`, for example 3.06 m at N = 64.
  R is also capped so the circle stays 0.5 m inside the walls. The circle is centred in the arena with a random
  phase, and all drones in a world share one height. Obstacles are not moved out of the way; the benchmark
  uses none.
- **Shared goal-task base:** goal_reach and circle_swap share one reward and termination implementation
  (`tasks/base.py: GoalTask`).
- **ORCA → sampling RVO (`baselines/orca.py`, name `rvo`):** this is the reciprocal-velocity-obstacle variant
  from van den Berg et al. 2008. It scores about 200 candidate velocities by `w/ttc + |v − v_pref|`, plus a wall
  penalty, in one batched op. It is not the ORCA linear program. If two drones are already inside the combined
  radius, only candidates that close the gap are penalised. Without that rule, RVO crashed 23% of drones at
  N = 8. `w_ttc = 2` and `margin = 0.15` were hand-tuned lightly on circle_swap at N = 8 and 32. APF and boids
  use untuned textbook-style gains.
- **Baselines see the actor's local observation.** All baselines read the same raw local observation as the
  learned actor: K nearest heard neighbours, comm radius, loss and latency. The comparison is information-fair.
- **Eval protocol:** every world plays exactly one episode from the same env seed for every method, so spawns,
  goals, drops and noise are identical. The policy acts deterministically (the mean action).
- **Metric definitions** (`eval/metrics.py`):
  - success: reached the goal and never collided.
  - reach: reached the goal (collisions allowed).
  - collisions per drone-minute: rising edges of the collision flag, divided by alive drone-time.
  - minimum separation: one sample per drone, its smallest centre distance to any other drone that was alive
    at the start of the step. Reported as p05 / p50 / min.
  - time to goal: first reach time, averaged over drones that reached.
- **Viz:**
  - `viz/record.py` stores frame 0 plus the pre-reset state after every step (taken from `info["final_state"]`).
  - `render_mp4.py` draws a top view and a side view with matplotlib Agg and the imageio-ffmpeg binary.
  - The replay viewer is one HTML file: three.js r128 from cdnjs with its own small orbit control, so no
    second CDN. It loads JSON by file picker, drag and drop, or `?file=` when served over http.

M4 choices:
- `eval/scaling.py` (`python -m swarm_brain.eval.scaling`) sweeps `--sweep n` or `--sweep loss` for one
  checkpoint plus the baselines. Each point is a full `evaluate` run with the same seed for every method. It
  writes JSON, a markdown table, a three-panel plot (success, collisions per drone-minute, time to goal), and
  optionally appends to the experiments log. The brief's `scripts/` list has no sweep script, so this is a
  module CLI rather than a new script.

Randomized-N training (2026-11-30, approved by the researcher):
- `task.active_drones: [lo, hi]` (default `null`, meaning all N): every reset draws an active count per world
  (`U{lo..hi}`). Active drones take slots `0..n−1`; the remaining slots are marked not alive for the whole
  episode and parked 5 m below ground. Comm, sensing, collisions, reward, loss masks and critic attention
  already ignore non-alive drones, so one batched env trains on many swarm sizes with no shape changes.
  circle_swap spaces its drones by the per-world count and applies the separation rule per world.
  Episode success and collision rates are computed over active drones only.
- Training throughput counts slot-steps, inactive slots included.

Original proposals:

1. **[OPEN] Drones cannot see the ground or walls.** Ground and out-of-bounds are failure modes, but the
   observation has no altitude or bounds information, so those collisions are unobservable.
   Proposal: **add height above ground (1) and clipped distances to the 6 arena faces (6) to the self
   observation**. Absolute position is available on hardware (Lighthouse), so this is deployable, and
   distances (not absolute pos) keep the policy translation-friendly.
2. **[OPEN] Action-smoothness penalty is on something the policy cannot observe.** With a first-order lag,
   the previous command is not recoverable from current velocity. Proposal: **add previous action (3) to
   the self observation**.
3. **[OPEN] Neighbour selection order under packet loss.** The brief masks after choosing K nearest. A real
   drone only knows neighbours it heard from, so dropped messages would be replaced by the next-nearest
   heard neighbour. Proposal: **choose the K nearest among received messages** (mask before topk). Same
   tests apply. The alternative is one config flag away if you prefer the brief's version.
4. **[OPEN] Downwash and the collision radius.** A point-mass ignores downwash, and a 0.05 m sphere lets
   drones pass 10 cm above each other — fatal on real Crazyflies, and Lighthouse error is up to ~10 cm.
   Proposal: **keep physical collision at the brief's 0.05 m sphere, but add a configurable safety
   ellipsoid (e.g. 0.12 m horizontal, 0.30 m vertical) used for the near-miss penalty and the
   min-separation metric.** Off by default would match the brief exactly; on is what hardware needs.
5. **[OPEN] Policy rate vs radio.** The landscape notes plan setpoints at 10 Hz over Crazyradio; the brief
   says 20 Hz. 20 Hz is fine for sim; decimation is a config value, so a 10 Hz variant is cheap to evaluate.
   Proposal: **keep 20 Hz**, add a 10 Hz eval in M4.
6. **Controller vs drag.** If the tracker ignores drag, steady-state velocity undershoots the command.
   Proposal: **the tracker feed-forwards nominal drag** (as a real velocity PID with integral would
   effectively do); wind is not compensated. Mismatch between nominal and true drag becomes a domain
   randomization knob later.
7. **Latency unit.** **Fixed latency in whole policy steps** (multiples of 50 ms), default 0.
8. **Dead drones.** If collisions terminate a drone, it stays in the tensors with `alive = False`: frozen,
   invisible to neighbours, ignored by the loss and the critic's attention.
9. **Landscape vs brief.** `docs/research/landscape.md` recommends a 2.5D fixed-altitude env, BenchMARL,
   and a spec-conditioned search task. I am following this brief (3D, own MAPPO, goal_reach/circle_swap)
   since it is the later instruction. Two cheap hooks keep the landscape path open: a `planar: bool`
   sim flag (z locked) and `Task.extra_obs` for a mission-spec vector. Neither changes defaults.
10. **ORCA.** True 3D ORCA needs a small LP per agent; vectorizing it in torch is doable but fiddly. Plan:
    decide at M3 between a batched projected-gradient ORCA and a sampling velocity-obstacle variant, and
    document whichever ships.
