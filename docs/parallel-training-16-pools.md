# Parallel training: 16 pools in one Gazebo world

Status note for branch `tracy/parallel-training`, written 2026-12-01.
All changes described here are uncommitted in the working tree and nothing has been pushed.
The branch was fast-forwarded locally to `9ffb0f0` ("adding deploy updates") before the work started.

## Goal

Speed up PPO training by simulating 16 copies of the pool, each with its own boat, side by side
in a single Gazebo instance, and collect a fixed number of steps per pool per iteration instead
of finishing (rounding up) whole episodes. Pools are indexed by boat so that a second boat per
pool (multi-agent, IPPO/MAPPO) can be added later without restructuring.

## What was built

### Environment

- `src/gym_gazebo/envs/pool_gym_env/pool_vec_v0.py` (new): `GazeboPoolVecEnv(pools)`.
  - Generates a temporary world file from `boat.world`: the four walls are copied once per pool
    as separate static models, shifted to each pool's origin (pools on a 1.60 m x 0.90 m pitch,
    `ceil(sqrt(pools))` columns, pool 0 at the origin). A top-down camera pose is added for the GUI.
  - Spawns `boat_<i>` for every pool from the xacro with `namespace:=boat_<i>`.
  - `reset()` places every boat and returns observations of shape `(pools, 6)`.
  - `step(actions)` with actions `(pools, 2)`: publishes all thrust commands while paused, unpauses
    for one control period, pauses, reads every boat's state with the `get_model_state` service.
    Returns `(observations, rewards, dones, infos)`. A pool whose episode ends is reset inside the
    same step; the old episode's last observation is in `info['terminal_observation']` and its
    totals in `info['episode']` (reward, steps, start/final/min distance, reached, goal, heading).
  - `halt()` zeroes all thrusters and pauses.
  - `Pool(GazeboPoolv0Env)` holds one boat's task state (goal, counters, domain randomisation),
    with observations relative to the pool origin.
- `src/gym_gazebo/envs/pool_gym_env/pool_gym_v0.py`: task logic split into reusable pieces
  (`_init_task`, `_begin_episode`, `_score_step`, origin-relative `_observation_from`) so the
  single-pool env and `Pool` share one implementation. Single-pool behaviour unchanged.
- `src/gym_gazebo/envs/gazebo_env.py`: `GazeboEnv.__init__(launchfile, launch_args=())`.
- `boat.launch`: new arg `spawn_boat` (default true); the vectorised env launches with
  `spawn_boat:=false` and its own `world_file`.
- `enph479_boat.xacro`: new `namespace` arg used by the thrust plugin topics (default `boat`).

### Training

- `src/watercraft/algorithms/ppo.py`:
  - `collect_rollout(env, model, observations, steps_per_pool)`: every pool takes exactly
    `steps_per_iteration / pools` steps per iteration. Episodes end whenever they end; an episode
    still running at the end of an iteration carries on in the next (observations are passed
    between rollouts, `env.reset()` is called once before the loop).
  - Bootstrapping: a reached goal gets next value 0; a timeout or a rollout cut gets the critic's
    value of that episode's last observation. `ends` marks episode ends and each pool's last step.
    The rollout is flattened pool-major so GAE never mixes pools.
  - Per-pool RNG state is saved in and restored from checkpoints.
  - Stats are NaN when no episode finished in an iteration; `best.pth` and the success streak
    only update when episodes finished. The print shows `episodes=N`.
- `src/watercraft/sim_env.py`: `make_vector(settings, seed)` builds the env and configures pool i
  with seed `seed + i`; `make` (single pool) unchanged; `stop` calls `halt()` when present.
- `src/watercraft/train.py`: PPO uses `make_vector`, other algorithms use `make`.
- `src/watercraft/config.py`: validates `sim.pools` (integer; only PPO may use more than 1;
  `steps_per_iteration` must be a multiple of `pools`).
- `configs/train.json`: `sim.pools: 16` (4096 steps per iteration = 256 per pool).

### Tests and docs

- `tests/test_ppo_pools.py` (new): fake vectorised env, checks exact step counts, pool-major
  order, carry-over across rollouts, next values and `ends`, and that GAE does not leak between
  pools or episodes.
- `tests/test_pool_vec.py` (new): env bookkeeping with Gazebo stubbed (skipped without ROS).
- `tests/test_refactor.py`: PPO test now uses the fake vectorised env.
- `tests/pools_diagnostic.py` (new): random actions in all pools, prints step rate, simulated
  time per step, long steps, episodes and boat positions.
- `README.md`: section "Training in several pools at once (PPO)".

## Findings that changed the design

1. **Physics rate capped at 1500 Hz** (`PHYSICS_RATE_HZ` in `pool_vec_v0.py`). At the default
   2500 Hz cap (or uncapped) with 16 boats, the physics thread never idles and `pause_physics`
   waits 100 to 190 ms for the world mutex, so a 0.1 s control step simulated over 1 s. At 1500 Hz
   pause takes under 1 ms. The env warns when steps run long (more than 1.5 periods).
   The proper long-term fix is deterministic stepping through a C++ world plugin.
2. **Walls stay separate models per pool.** Merging them into one static multi-link model loaded
   but boats drove straight through.
3. **Boat states via `get_model_state`** (about 0.06 ms per call). The `/gazebo/model_states`
   topic publishes at physics rate and rospy dropped most messages.

## Measured results

| Check | Result |
|---|---|
| Headless, random actions, 16 pools | 42.8 steps/s = 685 transitions/s (about 58/s with one pool) |
| With the Gazebo window open | about 450 transitions/s |
| Simulated time per 0.1 s step | mean 0.101 s, max 0.152 s; 11 of 1071 steps over 0.12 s |
| Trained policy `ppo_spin_local_1126` on 16 pools, 240 s | 1595 of 1598 episodes reached the goal, mean 67 steps |
| Walls | boats stop at the same place as in the single pool (x 0.549, y 0.199) |
| Unit tests | 45 of 48 pass; the 3 failures in `test_policy_contract.py` predate this work |

Screenshot of the 4x4 grid: `/tmp/claude-1000/-home-fizzer-RL-Watercraft/15cc6c8c-6784-424f-bd04-760f6f1d1983/scratchpad/gazebo_16_pools.png` (scratch; copy it if you want to keep it).

## Not yet verified

- PPO training end to end against real Gazebo. The new collection code has only run against the
  fake env in the tests. The first real iterations should take roughly 6 to 8 s each and print
  `episodes=` next to the success rate.

## Before training

- Change `train.run` in `configs/train.json`: it still names the existing run `ppo_spin_local_1126`.
- `minutes: 360` at this speed is roughly 15 million steps; consider setting `max_iterations`.
- Closing a run with the GUI open can leave `rosmaster`, `rosout` and `gzclient` behind
  (pre-existing behaviour of `sim_env.close`). Headless runs exit cleanly.

```bash
source /opt/ros/noetic/setup.bash
source src/gym_gazebo/envs/ros_ws/devel/setup.bash
GAZEBO_GUI=true  PYTHONPATH=src python3 tests/pools_diagnostic.py   # watch the 16 pools
GAZEBO_GUI=false PYTHONPATH=src python3 -m watercraft.train          # train
```

## Open questions discussed, not acted on

- `stop_success` and the time-limit budget: with fixed-step collection, a step or iteration
  budget is the usual choice; left as is.
- Whether the task is too simple: the trained policy reaches the goal in about 70 steps almost
  every time, so harder goals, headings or disturbances may be the next step.
- Sim-to-real beyond randomisation: system identification, actuator modelling, residual dynamics,
  smoothness rewards, action history, real-world fine-tuning.
- Multi-agent: IPPO is the existing PPO with parameter sharing across boats in one pool; MAPPO
  adds a centralised critic. Both build on this vectorised env.
