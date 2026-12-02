# Joint joystick + motion demo and the pure joystick base

Library 0.1.0.dev0 on NablaEngine 1.0.2 (forest engine), one H100 80GB per run, seed 0. Data: `joint.json` (evaluation curves on the
training clock, speed and memory of every run below).

## Pure joystick base for release

The released joystick policy is the actor EMA at update 6000 of the joystick demo's Adam run (`joystick.md`, row
"Adam"; `configs/demos/joystick_early.toml`, no motion clips). Its config resolves to the same values as the demo
config at this commit (the only difference is the later key `learner.aux = []`, its default), and the code of the
joystick path changed only by refactors since that run; a 30-update rerun of the demo config at this commit on an H100
gives the run's update-0 record bitwise and its update-10 and update-20 losses to 4 significant digits, the
run-to-run spread of the GPU programs without deterministic ops.

Release directory (`nablapo-export-policy`): `actor.npz` (sha256 `c93410a8...c48566`) and `policy_spec.json`
(`efa53331...496b36`), format `nablapo.policy/1`, task `joystick`, actor EMA, update 6000.

| Check | Result |
|---|---|
| `nablapo.policy.load` against the JAX actor on CPU, 5100 observations of the evaluation rollouts | max abs action difference 1.05e-5 with fp32 matmuls (action RMS 0.87); 0.043 (RMS 0.0025) against the training precision setting bf16x |
| `joystick_grid`, JAX actor from the checkpoint | planar 0.0206 m/s, yaw 0.0234 rad/s, 0 / 15 falls: the run's own evaluation, every value equal |
| `joystick_grid`, the released policy through the loader (NumPy, one host call per control step) | planar 0.0206 m/s, yaw 0.0234 rad/s, 0 / 15 falls |
| `joystick_grid_dr`, JAX actor from the checkpoint | planar 0.0282 m/s, yaw 0.0261 rad/s, 1 / 240 falls: the run's own evaluation, every value equal |
| `joystick_grid_dr`, the released policy through the loader | planar 0.0282 m/s, yaw 0.0262 rad/s, 1 / 240 falls |

## `configs/demos/joint_joystick_lafan1.toml`

One actor, goal `[tracking goal, joystick goal, mode]`; half of the resets start
joystick episodes, so each update has about 2048 tracking and 2048 joystick windows (the tracking demo has 2048
windows per update). Learner: the joystick demo's (Adam) with the tracking demo's network recipe
(`mup_silu_layernorm`: muP initialisation, SiLU, one-pass LayerNorm) and batch statistics per episode type
(`learner.window.group_stats`: the cotangent-clip median and the action-target step RMS over the tracking rows and
over the joystick rows separately). Evaluation inside training: `lafan1_nominal_origin` (the tracking demo's
protocol: MuJoCo Warp, every LAFAN1 clip once from its first frame, full-clip normalised return) on tracking episodes
and `joystick_grid` / `joystick_grid_dr` on joystick episodes. References at the same update counts: the tracking
demo's seed-0 run (`configs/demos/tracking_lafan1.toml`, docs/results/bench) and the joystick demo's Adam run.

Acceptance: `joystick_grid` inside the joystick demo's acceptance (no falls without DR, at most 5 % DR falls,
planar error at most 0.10 m/s); tracking clip returns comparable with the tracking demo at equal updates.

| Update | Training min | Clip return | Tracking demo | Failed clips | Planar / yaw error, no DR | Planar / yaw error, DR | Falls no DR / DR | Joystick demo planar, no DR / DR |
|---|---|---|---|---|---|---|---|---|
| 500 | 4.3 | 0.594 | 0.820 | 16 | 0.225 / 0.008 | 0.231 / 0.022 | 0 / 15, 29 / 240 | 0.200 / 0.207 |
| 1000 | 8.5 | 0.780 | 0.861 | 3 | 0.158 / 0.012 | 0.162 / 0.022 | 0 / 15, 3 / 240 | 0.118 / 0.145 |
| 2000 | 17.0 | 0.835 | 0.876 | 1 | 0.106 / 0.015 | 0.116 / 0.022 | 0 / 15, 1 / 240 | 0.014 / 0.027 |
| 3000 | 25.4 | 0.842 | 0.890 | 1 | 0.097 / 0.017 | 0.110 / 0.023 | 0 / 15, 0 / 240 | 0.014 / 0.021 |
| 4000 | 33.7 | 0.870 | 0.899 | 0 | 0.089 / 0.017 | 0.024 / 0.024 | 0 / 15, 1 / 240 | 0.014 / 0.023 |
| 5000 | 42.0 | 0.859 | 0.903 | 1 | 0.011 / 0.017 | 0.022 / 0.025 | 0 / 15, 0 / 240 | 0.021 / 0.030 |
| 6000 | 50.3 | 0.870 | 0.906 | 0 | 0.013 / 0.015 | 0.023 / 0.023 | 0 / 15, 0 / 240 | 0.021 / 0.028 |

0.50 s per update, peak GPU memory 42.7 GB. Joystick levels (first evaluated update with no falls without DR, DR
falls at most 5 % and the planar error at most the level): 0.15 at 10.6 min (1250 updates), 0.10 at 21.2 min (2500),
0.08 at 37.9 min (4500); the joystick demo: 4.8 min (750), 9.7 min (1500), 13.0 min (2000). From 2500 to 4000
updates the mean planar error without DR is held near 0.09-0.10 by one case: at 1.2 m/s forward the realized
velocity is 1.17-1.30 m/s short of the command (every other case at most 0.03 m/s); from 4500 on that case is at most
0.03 m/s. No episode without DR falls at any evaluation. Double support at 0.2 / 0.8 / 1.2 m/s forward at update
6000: 30.2 / 6.2 / 1.0 % of the steps, no step without a foot down in any case (joystick demo: 31.5 / 4.8 / 1.5 %).

The joystick evaluators are inside the acceptance from update 2500 on (with the 1.2 m/s case tracked from 4500). The tracking return is
comparable with the tracking demo's: 0.036 below it at 6000 updates (0.870 against 0.906), 0.041 at 2000, 0.048 at
3000 and 0.081 at 1000; no clip fails at 6000.

## Variants

Each row changes one setting against the plain composition (the demo config without `mup_silu_layernorm` and
`learner.window.group_stats`; seed 0).

| Run | Setting | Clip return at 1000 / 2000 / 3000 / 6000 | Planar error no DR at 3000 / 6000 | Planar error DR at 6000, falls no DR / DR | Joystick level 0.10 | s / update |
|---|---|---|---|---|---|---|
| demo | both | 0.780 / 0.835 / 0.842 / 0.870 | 0.097 / 0.013 | 0.023, 0 / 15, 0 / 240 | 2500 | 0.50 |
| plain composition | | 0.724 / 0.787 / 0.809 / 0.845 | 0.012 / 0.013 | 0.025, 0 / 15, 0 / 240 | 3000 | 0.46 |
| per-group batch statistics | `learner.window.group_stats = true` | 0.727 / 0.836 / 0.846 / 0.862 | 0.108 / 0.013 | 0.028, 0 / 15, 0 / 240 | 3500 | 0.46 |
| network recipe of the tracking demo | technique `mup_silu_layernorm` | 0.711 / 0.813 / 0.831 / - | 0.011 / - | - | 2500 | 0.50 |
| absolute tracking actions | `task.tracking.residual_action = false` | 0.594 / 0.715 / 0.788 / 0.825 | 0.016 / 0.015 | 0.028, 0 / 15, 0 / 240 | 2500 | 0.46 |
| tracking episodes only | `task.joystick_share = 0`, `learner.num_envs = 2048` | 0.820 / 0.835 / 0.865 / - | | | | 0.32 |
| tracking demo | `configs/demos/tracking_lafan1.toml` | 0.861 / 0.876 / 0.890 / 0.906 | | | | |

Double support at 0.2 / 0.8 / 1.2 m/s at 6000 updates: plain composition 32.0 / 4.5 / 0.5 %, absolute tracking
actions 30.0 / 7.0 / 2.5 %, per-group batch statistics in `joint.json`. The tracking-only row has the plain
composition's learner and 2048 tracking windows per update, as the tracking demo and the joint runs; its clip return
at 3000 updates is 0.025 below the tracking demo's and 0.056 above the plain composition's. The per-group run went
from 3000 to 6000 updates by resuming from its full checkpoint at 3000.
