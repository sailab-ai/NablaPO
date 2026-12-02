# Bench family, released bench policies, WM mode and NablaEngine 1.0.2

Library 0.1.0.dev0 on NablaEngine 1.0.2. Bench training on one RTX 2080 Ti per run; tracking on one
H100 80GB per run.

## Released bench policies through the policy format

The 16 bench policies of the internal preview, converted to the policy format (in the preview tree: `bench/policies/`) and run through
`nablapo.policy.load` in the original simulators (dm_control 1.0.51 with MuJoCo 4.0.0, Brax 0.14.2 with the mjx
backend; 10 deterministic episodes, seed 12345): every mean return equals the one the preview's own loader gives in the
same simulators. Against the returns recorded at the internal preview (its `bench/policies/*/eval.json`, earlier simulator versions):

| Policy | Return | Recorded | Policy | Return | Recorded |
|---|---|---|---|---|---|
| dmc acrobot-swingup | 273.43 | 273.43 | dmc pendulum-swingup | 794.90 | 794.90 |
| dmc acrobot-swingup_sparse | 157.50 | 157.50 | dmc reacher-hard | 977.70 | 977.70 |
| dmc cartpole-swingup | 882.84 | 882.84 | dmc walker-run | 934.94 | 934.54 |
| dmc cartpole-swingup_sparse | 767.00 | 767.00 | dmc walker-walk | 982.16 | 982.15 |
| dmc cheetah-run | 923.51 | 923.51 | brax ant | 7387.04 | 7466.01 |
| dmc finger-spin | 965.00 | 965.00 | brax halfcheetah | 17939.85 | 17928.56 |
| dmc hopper-hop | 470.68 | 469.36 | brax hopper | 3276.25 | 3275.81 |
| dmc hopper-stand | 950.28 | 950.28 | brax walker2d | 6978.41 | 6949.03 |

Data: `bench_policies_original.json`.

## Generic bench configuration (`configs/bench/default.toml`)

Final evaluation return (`configs/eval/bench_nominal.toml`, the training environment, 128 deterministic episodes)
after 24414 updates, the library against the preview trainer with its default configuration on the same engine:

| Task | Library | Preview trainer |
|---|---|---|
| cheetah-run (seed 0) | 928.7 | 921.5 |
| walker-walk (seed 0) | 982.8 | 983.9 |
| cartpole-swingup (seed 0) | 881.5 | 867.6 |
| finger-spin (seeds 0 / 1 / 2) | 986.2 / 870.9 / 985.8 | 438.5 / 493.5 / 438.5 |

On finger-spin the preview trainer underperforms (its training reward is 0.30 per step at update 1220 against 0.79 for
the library); the cause was not found. The library's return is at the level of the released finger-spin policy (965).

## WM examples of the preview (`configs/bench/wm_imagine.toml`, `wm_jac.toml`), cheetah-run, 2000 updates

| Example | Library (seeds 0 / 1) | Preview trainer (seeds 0 / 1) |
|---|---|---|
| imagine (`wm.mode = both`) | 497.1 / 442.4 | 490.2 / 389.3 |
| jac (`wm.mode = backward`) | 711.6 / 671.2 | 509.3 / 806.9 |

## Tracking on NablaEngine 1.0.2

`configs/eval/lafan1_nominal_origin.toml`, first evaluated crossings on the training clock, seed 0, 24000 updates;
reference: the five seeds of the final configuration (`docs/results/reference/nablamimic_arxiv_v2_lafan1.json`, 5.9 +-
0.6 / 7.5 +- 0.5 / 11.1 +- 1.2 / 23.3 +- 1.1 / 49.5 +- 3.2 min, 0.9304 +- 0.0030 at 24000 updates).

| Config (engine) | 0.866 | 0.875 | 0.882 | 0.90 | 0.92 | Return at 24000 |
|---|---|---|---|---|---|---|
| `nablamimic_arxiv_v2/lafan1_tracking.toml` (tree) | 5.8 min (1181) | 8.3 (1735) | 13.9 (2985) | 24.2 (5287) | 54.5 (11984) | 0.9287 |
| `demos/tracking_lafan1.toml` (forest) | 5.9 min (1252) | 9.0 (1897) | 10.6 (2225) | 17.3 (3669) | 53.1 (11228) | 0.9291 |

Minutes (updates); no clip fails at 24000 updates. `demos/tracking_lafan1.toml` is this configuration on the forest
engine; its seed-0 run is the second row.
