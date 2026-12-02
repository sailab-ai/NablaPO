# Reproduction of the final LAFAN1 tracking configuration

Library 0.1.0.dev0, one H100 80GB per run (0.26-0.27 s per update; the reference ran at 0.25 s on an RTX PRO
6000), NablaEngine 0.1.0 training physics, 24000 updates. Metric: full-clip normalised return of the Polyak-averaged
actor under `configs/eval/lafan1_nominal_origin.toml` (MuJoCo Warp, every LAFAN1 clip once, reference velocity at the
body origin). Times are the first evaluated crossing (linear interpolation between evaluations) on the
training-loop clock, without start-up compilation and evaluation. Reference: the five seeds of the configuration,
`docs/results/reference/nablamimic_arxiv_v2_lafan1.json` (curve `nominal_origin`); minutes as mean +- sd over seeds.
Compact data: `lafan1_v2_reproduction.json`.

## `configs/paper/nablamimic_arxiv_v2/lafan1_tracking.toml` (the papers' final configuration)

| Level | Reference (5 seeds), min | Seed 0 | Seed 1 | Seed 2 | Mean +- sd (3 seeds), min | Updates, seeds 0 / 1 / 2 (reference range) |
|---|---|---|---|---|---|---|
| 0.866 | 5.9 +- 0.6 | 6.5 | 5.9 | 5.6 | 6.0 +- 0.5 | 1449 / 1276 / 1223 (1151-1414) |
| 0.875 | 7.5 +- 0.5 | 8.0 | 7.8 | 7.7 | 7.8 +- 0.1 | 1784 / 1711 / 1690 (1705-1986) |
| 0.882 | 11.1 +- 1.2 | 10.9 | 11.6 | 9.7 | 10.7 +- 0.9 | 2437 / 2546 / 2136 (2197-2872) |
| 0.90 | 23.3 +- 1.1 | 26.2 | 22.9 | 26.3 | 25.1 +- 1.9 | 5860 / 5090 / 5826 (5188-5931) |
| 0.92 | 49.5 +- 3.2 | 67.0 | 39.4 | 53.6 | 53.3 +- 13.8 | 15042 / 8791 / 11939 (10452-12593) |
| return at 24000 updates | 0.9304 +- 0.0030 | 0.9265 | 0.9282 | 0.9298 | 0.9282 +- 0.0017 | |

No seed fails a clip at 24000 updates (reference: none). Minutes on the H100 are about 5-8 % longer per update than on
the reference card; the update counts compare directly.

## Policy loader

`nablapo.policy.load` (SiLU, one-pass LayerNorm, muP-initialised networks) on the release exported from seed 0 at
update 24000 equals the JAX actor with fp32 matmuls to 8.6e-6 on CPU (action RMS 1.06).
