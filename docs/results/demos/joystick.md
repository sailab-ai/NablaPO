# Joystick demo, early version

Library 0.1.0.dev0 on NablaEngine 1.0.2 (forest
engine; the Adam and the Muon runs with the same training code), one H100 80GB per run, seed 0. Reward terms and their approval items: `joystick_reward_terms.md`. Data:
`joystick_early.json` (evaluation curves on the training clock and the per-command values of the last checkpoint).

Evaluation inside training (`configs/eval/joystick_grid.toml`: 15 commands across vx -0.8..1.2 m/s, vy +-0.4 m/s and
yaw rate up to 1.2 rad/s, each held 10 s from standing, no DR; `joystick_grid_dr.toml`: the same commands, 16
environments each, with the eight generic DR terms of the training config, pushes included). Tracking error = |realized
mean velocity - command| over the last 8 s (planar, m/s; yaw rate, rad/s), averaged over the commands. Double support =
share of those steps with both feet down.

Acceptance: no falls without DR, at most 5 % of the DR episodes fall, planar error at most 0.10 m/s.

## `configs/demos/joystick_early.toml`: Adam against Muon (6000 updates)

The demo's actor optimizer is Adam. The Muon row is the same config with Muon on the actor's hidden matrices
(`muon_actor`, RMS 0.1). Muon reaches the 0.10 level 2.2 min earlier, but its gait is worse at speed: no double support
at 1.2 m/s forward and flight phases backwards. The demo keeps Adam for the gait.

| Optimizer | s / update | Planar error <= 0.15 | <= 0.10 | <= 0.08 | Planar / yaw error, no DR | Planar / yaw error, DR | Falls no DR / DR | Double support 0.2 / 0.8 / 1.2 m/s |
|---|---|---|---|---|---|---|---|---|
| Muon | 0.61 | 7.5 min (750) | 7.5 min (750) | 12.7 min (1250) | 0.015 / 0.020 | 0.021 / 0.026 | 0 / 15, 1 / 240 | 28.0 / 3.3 / 0.0 % |
| Adam | 0.39 | 4.8 min (750) | 9.7 min (1500) | 13.0 min (2000) | 0.021 / 0.023 | 0.028 / 0.026 | 0 / 15, 1 / 240 | 31.5 / 4.8 / 1.5 % |

Levels: first evaluated update on the training clock (minutes, updates) with no falls without DR, DR falls <= 5 % and
the planar error without DR at most the level. Errors, falls and contact shares at update 6000.

Muon learning curve (the variant):

| Update | Training min | Planar error (no DR) | Yaw-rate error (no DR) | Falls (no DR) | Planar error (DR) | Yaw-rate error (DR) | Falls (DR) |
|---|---|---|---|---|---|---|---|
| 500 | 4.9 | 0.151 | 0.008 | 0 / 15 | 0.174 | 0.012 | 25 / 240 |
| 750 | 7.5 | 0.098 | 0.008 | 0 / 15 | 0.110 | 0.012 | 0 / 240 |
| 1250 | 12.7 | 0.007 | 0.011 | 0 / 15 | 0.021 | 0.020 | 0 / 240 |
| 3000 | 30.8 | 0.011 | 0.016 | 0 / 15 | 0.020 | 0.023 | 0 / 240 |
| 6000 | 61.0 | 0.015 | 0.020 | 0 / 15 | 0.021 | 0.026 | 1 / 240 |

With Muon the DR fall rate stays at 0-0.8 % of the 10 s episodes from update 750 on (Adam: the same from update 750).
Double support at speed is lower with Muon (0 % at 1.2 m/s forward); at -0.8 m/s backwards 1.25 % of the steps have no
foot down (no DR).

## WM variant `configs/demos/joystick_early_wm.toml` (3000 updates)

`wm.mode = backward`: the simulator's forward values with each step's derivatives from the world model. The variant
uses Adam like the base demo; the Muon row adds `muon_actor`.

| Optimizer | s / update | Planar error <= 0.15 | <= 0.10 | <= 0.08 | Planar / yaw error, no DR | Planar / yaw error, DR | Falls no DR / DR | Double support 0.2 / 0.8 / 1.2 m/s |
|---|---|---|---|---|---|---|---|---|
| Adam | 0.74 | 12.5 min (1000) | 15.6 min (1250) | 15.6 min (1250) | 0.011 / 0.026 | 0.018 / 0.028 | 0 / 15, 0 / 240 | 30.5 / 18.5 / 14.8 % |
| Muon | 0.77 | 12.7 min (1000) | 38.6 min (3000) | 38.6 min (3000) | 0.013 / 0.033 | 0.026 / 0.038 | 0 / 15, 5 / 240 | 31.3 / 18.0 / 15.5 % |

With Muon the WM variant's planar error stays at 0.10-0.16 m/s from update 1000 to 2500 with 1.7-5.8 % DR falls and
reaches 0.013 m/s only at update 3000; with Adam it is below 0.03 m/s from update 1250 with at most 0.4 % DR falls.
