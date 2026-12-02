# Terrain family and the minimal multi-terrain demo

Library 0.1.0.dev0 on NablaEngine 1.0.2 (forest engine, terrain build: every robot geom with a floor
pair collides with the terrain, analytic heightfield contacts, 320 constraint rows); one A40 48GB per run, seed 0,
2026-11-29. Evaluation inside training with `configs/eval/terrain_lanes.toml` (480 deterministic episodes, 16 per
tile, the mean speed command 0.75 m/s, no DR or noise): success = the share of episodes that cross the finish line,
falls = the share that fall; and the two scripted protocols `terrain_stand_step` and `terrain_flat_steady` (16
episodes per case on the first flat tile).

## Demo (`configs/demos/terrain_minimal.toml`)

Three types (flat; rough with peak bumps 0.02 to 0.10 m; stairs with 5 risers of 0.05 to 0.23 m up and down) x 10
levels, every level open from the start (no curriculum), the learner's technique blocks with a replay of 250
collector steps of 2048 envs, 1500 updates. 0.52 s per update, 8.4 GB peak GPU memory; compilation 26 s.

Success per type, mean over its 10 levels (falls in parentheses); minutes of training (evaluation time excluded):

| Update | Minutes | flat | rough | stairs | All |
|---|---|---|---|---|---|
| 100 | 1.0 | 0.00 (0.17) | 0.00 (0.23) | 0.00 (0.38) | 0.00 (0.26) |
| 200 | 1.8 | 1.00 (0.00) | 0.09 (0.91) | 0.00 (1.00) | 0.36 (0.64) |
| 300 | 2.7 | 1.00 (0.00) | 0.94 (0.06) | 0.07 (0.35) | 0.67 (0.14) |
| 400 | 3.6 | 1.00 (0.00) | 1.00 (0.00) | 0.30 (0.70) | 0.77 (0.23) |
| 500 | 4.5 | 1.00 (0.00) | 1.00 (0.00) | 0.86 (0.14) | 0.95 (0.05) |
| 600 | 5.3 | 1.00 (0.00) | 1.00 (0.00) | 1.00 (0.00) | 1.00 (0.00) |
| 1000 | 8.9 | 1.00 (0.00) | 1.00 (0.00) | 0.99 (0.01) | 1.00 (0.00) |
| 1500 | 13.2 | 1.00 (0.00) | 1.00 (0.00) | 1.00 (0.00) | 1.00 (0.00) |

Stairs success per level (riser 0.05 to 0.23 m):

| Update | L0 | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | L9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 300 | 0.75 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 400 | 1.00 | 1.00 | 0.94 | 0.06 | 0 | 0 | 0 | 0 | 0 | 0 |
| 500 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.75 | 0.81 | 0.75 | 0.31 |
| 600 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Success first reaches 0.5 at update 250 (2.3 min), 0.9 at 500 (4.5 min) and 1.0 at 600 (5.3 min); from 600 to 1500
every evaluation is at least 0.998 (one fall in 480 episodes at updates 700 to 1000, none at 1250 and 1500). An
earlier run of the same task with a replay of 1000 x 4096 (19.2 GB, 26.4 GB peak, A100) crossed the same thresholds at
updates 250, 500 and 600.

Scripted scenarios at update 1500 (forward speed over each segment after its first second, mean over 16 episodes; no
falls in any case at any evaluation after update 100):

| Scenario | Command (m/s) | Speed (m/s) | Error (m/s) |
|---|---|---|---|
| `flat_steady` | 0.3 | 0.44 | 0.14 |
| `flat_steady` | 0.6 | 0.61 | 0.01 |
| `flat_steady` | 1.0 | 0.98 | 0.02 |
| `stand_step`, zero-command second | 0.0 | 0.32 | 0.32 |
| `stand_step`, after the step | 0.5 / 0.75 / 1.0 | 0.50 / 0.67 / 0.88 | 0.02 / 0.08 / 0.12 |

The scenarios show the evaluation hook; the minimal demo is not trained on zero or slow commands (its command range
is 0.5 to 1.0 m/s), so it does not stand still on a zero command and walks faster than 0.3 m/s when commanded 0.3.
Zero and slow commands need a standing rule in the clock and a command process with stops and starts inside an
episode (docs/terrain.md), which the minimal demo does not have.

## Checks

- CPU tests (`tests/test_terrain.py`): generator geometry (nested stair boxes 5 cm below the ground, tread heights),
  the source's JAX surface against its NumPy surface, gradient rules, registries, the task interface on CPU, the reset
  select replacing every state leaf, a zero-weight term leaving the reward bitwise unchanged, held-out types and
  levels, WM state replacement, the evaluation records; the mirror maps applied twice are the identity, and on lanes
  symmetric in y the observations of a mirrored state equal the mirrored observations (scan, proprioception); the gait
  clock's speed table, command gate and phase restart; saved start rows and a component's start override; the
  auxiliary models' tables reaching the env.
- GPU (`verify/checks.py`, `check_terrain`, A100): NablaEngine's terrain rays against the source's JAX surface on 8000
  points of a 4-level terrain: largest difference 1.3 cm; the sensor scene with a visual-only 0.3 m box returns 0.30 m
  on it and 0.00 m beside it; four steps from reset states and their window gradient finite.
- Auxiliary models on GPU (A40): a registered model (running mean of the forward velocity) and a reward term reading
  it through `env.aux` trained 40 updates of the demo, its state was in the full checkpoint, and the run resumed from
  it.
