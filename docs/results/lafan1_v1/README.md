# Reproduction of the arXiv v1 LAFAN1 results

Library 0.1.0.dev0, one H100 80GB per run (0.36-0.38 s per update; the
references ran at 0.37 s on an RTX PRO 6000), NablaEngine 0.1.0 training physics. Metric: full-clip normalised return
under `configs/eval/lafan1_nominal_origin.toml` (MuJoCo Warp, every LAFAN1 clip once, reference velocity at the body
origin, the Polyak-averaged actor where the configuration keeps one). Times are first evaluated crossings on the
training-loop clock without start-up and evaluation. Reference: `docs/results/reference/nablamimic_arxiv_v1_lafan1.json`
(curve set `curves_origin`: the paper's runs re-scored with this protocol). The band is the per-update range of the
reference seeds. Compact data: `lafan1_v1_reproduction.json`.

The posted arXiv v1 (Appendix D, Table 10) states the residual configuration with a survival mask, no policy average
and a 500-update warmup (`configs/paper/nablamimic_arxiv_v1/lafan1_residual.toml`). The internal preview's default (a
Polyak-averaged actor, 100-update warmup, no mask) is the earlier recipe of the paper's later version
(`configs/paper/nablamimic_arxiv_v2/lafan1_residual_ema_w100.toml`); both are reproduced below.

## v1 residual configuration (`nablamimic_arxiv_v1/lafan1_residual.toml`), seed 0

Compared by updates (the clock of this run includes its evaluations).

| Updates | 4000 | 8000 | 12000 | 16000 | 20000 | 24000 | 28000 | 30000 |
|---|---|---|---|---|---|---|---|---|
| reference range (3 seeds) | 0.797-0.830 | 0.847-0.856 | 0.867-0.869 | 0.876-0.878 | 0.876-0.878 | 0.875-0.881 | 0.879-0.881 | 0.877-0.880 |
| seed 0 | 0.842 | 0.853 | 0.864 | 0.876 | 0.879 | 0.878 | 0.878 | 0.877 |

No clip fails at 30000 updates (reference: none).

## v1 absolute configuration (`nablamimic_arxiv_v1/lafan1_absolute.toml`), seed 0, 1 h

| | Return @0.5 h | @1 h | Updates to 0.82 (reference range) | Updates to 0.85 (reference range) |
|---|---|---|---|---|
| seed 0 | 0.815 | 0.848 | 4231 (2990-4057) | 9469 (8976-9854) |

21 of 37 evaluations in the first hour lie inside the reference band.

## Preview default (`nablamimic_arxiv_v2/lafan1_residual_ema_w100.toml`, reference `residual_ema_w100`)

| Run | Return @0.5 h | @1 h | @2 h | @3 h | Minutes to 0.85 (reference range) | Failed clips at end |
|---|---|---|---|---|---|---|
| seed 0 | 0.879 | 0.899 | 0.913 | 0.915 | 10.8 (12.4-13.1) | 0 |
| seed 2 (1 h) | 0.878 | 0.896 | | | 10.1 | 0 |
| seed 1 | 0.861 | 0.866 | 0.890 | 0.899 | 9.9 | 0 |

Reference at 3 h (seeds 0-2): 0.913-0.920. Seed 1 carries a constant right-wrist-yaw offset (up to 0.67 rad, 0.33 rad
at 3 h) that lowers its body-orientation term; seed 0 of the reference shows the same offset, and the per-update
training statistics of seeds 0 and 1 agree within noise.

## Policy loader

`nablapo.policy.load` on the release exported from the preview-default seed-0 checkpoint at update 29685 equals the
JAX actor on 256 observations of reset states: largest absolute difference 1.1e-5 on CPU and 7.6e-6 on the H100 with
fp32 matmuls (5.0e-3 against the TF32 matmuls of training), at an action RMS of 0.89. Reports:
`docs/results/verify/policy_loader_{cpu,gpu}.json`.
