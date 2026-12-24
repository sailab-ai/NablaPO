# Dexhand family and its four demos

Library 0.1.1 on NablaEngine 1.0.5, NVIDIA GH200 (96 GB of GPU memory), 2026-12-10 and 2026-12-11. Evaluation inside
training (`configs/eval/dexhand_nominal.toml`, actor EMA, every 25 updates: one rollout from the clip's unperturbed
first frame and 256 from starts perturbed as training's, the whole clip, 20 solver iterations, fp32 matrix products).
Clips: the Hugging Face dataset `retarget/retarget_full` at revision `1bb88b0` (`scripts/download_dexhand.sh`, checked
against `scripts/dexhand.sha256`), 50 Hz, a floating right hand that grasps an object and lifts it.

| Demo | Hand | Clip | Frames | Lift |
|---|---|---|---|---|
| `dexhand_apple.toml` | 12 finger joints (XHand) | `hrdexdb_24f/xhand/right/apple-0/0` | 102 | 26 cm |
| `dexhand_apple_allegro.toml` | 16 finger joints (Allegro) | `hrdexdb_24f/allegro/right/apple-0/0` | 102 | 26 cm |
| `dexhand_oakink.toml` | 12 finger joints (XHand) | `oakink_lifted/xhand/right/oakink_0000_right_A01002_00/0` | 86 | 24 cm |
| `dexhand_oakink_allegro.toml` | 16 finger joints (Allegro) | `oakink_lifted/allegro/right/oakink_0000_right_A01002_00/0` | 86 | 24 cm |

Success: no termination, and the object within 5 cm of its last reference position at the clip's end. Errors are means
over the clip's frames and the 256 perturbed rollouts; "final" is the object's distance from its last reference
position, "max" the largest object position error of a rollout.

## Three seeds per demo (exact gradients)

Seeds 0, 1 and 2, every run reported, one learner configuration for the four demos (2048 environments, 32-step
windows) and no tuning per clip or per seed. Each run has a GH200 to itself, four runs at a time on one node, and a
budget of 3000 updates or 0.4 training hours, whichever comes first; the apple runs end on the time budget. These
twelve runs used the family's code packaged as a plug-in of the same library version: the same scene, reward,
termination, action and learner configuration as the configs here. Seed 0 of each demo was run again with this
repository's code (next section): at updates 25, 50, 100, 250 and 1000 its success and mean object error are equal to
the plug-in's seed 0 in the digits shown below.

Last evaluation of each run:

| Demo | Seed | Updates | Training min | Success | Object error mean / final / max (mm) | Object orientation error (deg) | Fingertip error (mm) | Return |
|---|---|---|---|---|---|---|---|---|
| `dexhand_apple` | 0 | 2707 | 24.0 | 1.000 | 3.3 / 0.6 / 15.9 | 1.0 | 5.2 | 0.978 |
| | 1 | 3000 | 23.8 | 1.000 | 3.3 / 0.5 / 16.4 | 1.0 | 5.2 | 0.978 |
| | 2 | 2579 | 24.0 | 1.000 | 3.2 / 0.8 / 16.1 | 1.0 | 5.4 | 0.977 |
| `dexhand_apple_allegro` | 0 | 1914 | 24.0 | 1.000 | 3.3 / 0.9 / 13.7 | 1.0 | 6.7 | 0.978 |
| | 1 | 2047 | 24.0 | 1.000 | 3.4 / 1.2 / 15.8 | 1.0 | 6.8 | 0.979 |
| | 2 | 2010 | 24.0 | 1.000 | 3.4 / 1.6 / 13.7 | 1.0 | 6.6 | 0.979 |
| `dexhand_oakink` | 0 | 3000 | 21.1 | 1.000 | 2.6 / 1.8 / 11.2 | 1.8 | 5.9 | 0.984 |
| | 1 | 3000 | 20.8 | 1.000 | 2.4 / 1.6 / 11.2 | 1.7 | 6.1 | 0.984 |
| | 2 | 3000 | 21.1 | 1.000 | 2.5 / 1.7 / 11.3 | 1.7 | 6.2 | 0.983 |
| `dexhand_oakink_allegro` | 0 | 3000 | 21.0 | 1.000 | 2.5 / 1.6 / 14.7 | 1.4 | 6.3 | 0.985 |
| | 1 | 3000 | 20.8 | 1.000 | 2.7 / 1.8 / 15.8 | 1.7 | 6.8 | 0.984 |
| | 2 | 3000 | 21.0 | 1.000 | 2.5 / 1.1 / 13.0 | 1.5 | 6.6 | 0.985 |

No rollout is terminated at the last evaluation of any run, and the unperturbed rollout succeeds in all twelve.

Convergence, as success / mean object error (mm) on the perturbed starts, seeds 0, 1, 2 in each cell:

| Demo | Update 25 | Update 50 | Update 100 | Update 250 | Update 1000 |
|---|---|---|---|---|---|
| `dexhand_apple` | 1.00 1.00 1.00 / 11.4 11.4 11.1 | 1.00 1.00 1.00 / 5.3 4.9 5.2 | 1.00 1.00 1.00 / 4.9 4.7 4.8 | 1.00 1.00 1.00 / 4.2 3.9 4.2 | 1.00 1.00 1.00 / 3.7 3.3 3.4 |
| `dexhand_apple_allegro` | 0.75 0.33 0.91 / 13.8 15.8 12.1 | 1.00 1.00 1.00 / 7.8 7.9 6.3 | 1.00 1.00 1.00 / 5.5 5.3 5.5 | 1.00 1.00 1.00 / 4.9 4.7 5.1 | 1.00 1.00 1.00 / 4.0 3.9 3.9 |
| `dexhand_oakink` | 0.20 0.33 0.09 / 70.7 54.0 81.5 | 1.00 1.00 1.00 / 6.7 7.3 8.8 | 1.00 1.00 1.00 / 4.5 4.8 5.8 | 1.00 1.00 1.00 / 3.5 3.1 3.4 | 1.00 1.00 1.00 / 2.5 2.5 2.5 |
| `dexhand_oakink_allegro` | 0.02 0.00 0.01 / 50.3 34.7 32.0 | 1.00 0.26 1.00 / 12.6 26.3 12.6 | 1.00 1.00 1.00 / 7.8 10.1 5.6 | 1.00 1.00 1.00 / 4.7 5.8 4.9 | 1.00 1.00 1.00 / 2.8 3.0 2.8 |

Every run reaches success 0.99 by update 50, except seed 1 of `dexhand_oakink_allegro` (update 75), and no later
evaluation of any run falls below 0.99. On the apple clip with the 12-joint hand the success criterion does not
separate checkpoints: it is met at the first evaluation of all three seeds, and only the tracking errors show the
training. The other three demos start between 0.00 and 0.91.

Median time per update: 0.50-0.58 s (`dexhand_apple`), 0.74-0.79 s (`dexhand_apple_allegro`), 0.42-0.43 s (the two
OakInk demos). The training minutes include the evaluations and checkpoints.

## Seed 0 of each demo, with this repository's code

The configs as they are: 3000 updates, no time budget, each run alone on a GH200 (`dexhand_apple` in a job of its own,
the other three at the same time on one node). All 120 evaluations of each run are kept (updates 25 to 3000).

`configs/demos/dexhand_apple.toml`:

| Update | Training min | Success | Terminated | Object error mean / final / max (mm) | Object orientation error (deg) | Fingertip error (mm) | Palm error (mm) | Return |
|---|---|---|---|---|---|---|---|---|
| 25 | 0.1 | 1.000 | 0.000 | 11.4 / 23.1 / 37.3 | 5.1 | 14.3 | 14.8 | 0.903 |
| 50 | 0.3 | 1.000 | 0.000 | 5.3 / 4.4 / 22.1 | 3.7 | 8.8 | 12.5 | 0.959 |
| 100 | 0.5 | 1.000 | 0.000 | 4.9 / 1.9 / 23.2 | 3.1 | 8.7 | 14.1 | 0.962 |
| 250 | 1.5 | 1.000 | 0.000 | 4.2 / 2.5 / 20.8 | 2.4 | 7.5 | 12.2 | 0.969 |
| 500 | 3.7 | 1.000 | 0.000 | 4.0 / 3.0 / 20.1 | 1.7 | 6.5 | 11.2 | 0.973 |
| 1000 | 8.2 | 1.000 | 0.000 | 3.7 / 3.2 / 15.8 | 1.3 | 6.2 | 10.5 | 0.975 |
| 2000 | 17.7 | 1.000 | 0.000 | 3.3 / 0.7 / 16.1 | 1.0 | 5.2 | 9.8 | 0.977 |
| 3000 | 26.8 | 1.000 | 0.000 | 3.2 / 0.6 / 15.5 | 1.1 | 5.2 | 10.0 | 0.978 |

`configs/demos/dexhand_apple_allegro.toml`:

| Update | Training min | Success | Terminated | Object error mean / final / max (mm) | Object orientation error (deg) | Fingertip error (mm) | Palm error (mm) | Return |
|---|---|---|---|---|---|---|---|---|
| 25 | 0.1 | 0.746 | 0.203 | 13.8 / 75.0 / 291.1 | 7.1 | 13.1 | 12.3 | 0.896 |
| 50 | 0.3 | 1.000 | 0.000 | 7.8 / 9.6 / 23.7 | 5.7 | 10.8 | 10.3 | 0.938 |
| 100 | 0.6 | 1.000 | 0.000 | 5.5 / 3.2 / 24.2 | 4.3 | 11.4 | 9.3 | 0.954 |
| 250 | 2.2 | 1.000 | 0.000 | 4.9 / 7.4 / 19.0 | 2.5 | 9.3 | 8.4 | 0.968 |
| 500 | 5.6 | 1.000 | 0.000 | 4.0 / 2.2 / 15.7 | 1.2 | 8.2 | 7.4 | 0.975 |
| 1000 | 12.3 | 1.000 | 0.000 | 4.0 / 2.4 / 22.8 | 1.5 | 7.6 | 7.9 | 0.975 |
| 2000 | 25.2 | 1.000 | 0.000 | 3.4 / 1.0 / 13.7 | 1.0 | 6.6 | 7.3 | 0.978 |
| 3000 | 37.6 | 1.000 | 0.000 | 3.4 / 1.0 / 13.4 | 1.1 | 6.7 | 7.2 | 0.978 |

`configs/demos/dexhand_oakink.toml`:

| Update | Training min | Success | Terminated | Object error mean / final / max (mm) | Object orientation error (deg) | Fingertip error (mm) | Palm error (mm) | Return |
|---|---|---|---|---|---|---|---|---|
| 25 | 0.1 | 0.195 | 0.789 | 70.7 / 256.3 / 378.6 | 23.0 | 13.6 | 19.8 | 0.656 |
| 50 | 0.2 | 1.000 | 0.000 | 6.7 / 5.3 / 39.1 | 8.4 | 12.8 | 16.9 | 0.928 |
| 100 | 0.6 | 1.000 | 0.000 | 4.5 / 1.7 / 16.5 | 6.5 | 10.3 | 16.9 | 0.953 |
| 250 | 1.6 | 1.000 | 0.000 | 3.5 / 4.2 / 12.2 | 2.4 | 7.8 | 13.1 | 0.974 |
| 500 | 3.3 | 1.000 | 0.000 | 2.8 / 3.4 / 11.8 | 2.1 | 6.7 | 10.8 | 0.980 |
| 1000 | 6.8 | 1.000 | 0.000 | 2.5 / 2.6 / 14.0 | 2.0 | 6.3 | 10.1 | 0.982 |
| 2000 | 14.0 | 1.000 | 0.000 | 2.6 / 1.8 / 11.3 | 1.8 | 6.0 | 9.4 | 0.984 |
| 3000 | 21.1 | 1.000 | 0.000 | 2.6 / 1.8 / 11.2 | 1.8 | 5.9 | 9.2 | 0.984 |

`configs/demos/dexhand_oakink_allegro.toml`:

| Update | Training min | Success | Terminated | Object error mean / final / max (mm) | Object orientation error (deg) | Fingertip error (mm) | Palm error (mm) | Return |
|---|---|---|---|---|---|---|---|---|
| 25 | 0.1 | 0.023 | 0.922 | 50.3 / 267.9 / 374.6 | 14.2 | 13.7 | 11.1 | 0.752 |
| 50 | 0.3 | 1.000 | 0.000 | 12.6 / 16.8 / 34.4 | 8.7 | 14.2 | 11.7 | 0.900 |
| 100 | 0.5 | 1.000 | 0.000 | 7.8 / 7.2 / 30.1 | 8.3 | 15.1 | 11.3 | 0.927 |
| 250 | 1.5 | 1.000 | 0.000 | 4.7 / 4.5 / 24.3 | 2.5 | 10.4 | 10.0 | 0.968 |
| 500 | 3.2 | 1.000 | 0.000 | 3.6 / 7.4 / 17.3 | 2.1 | 9.0 | 8.9 | 0.974 |
| 1000 | 6.8 | 1.000 | 0.000 | 2.8 / 2.9 / 19.3 | 1.4 | 7.7 | 6.4 | 0.982 |
| 2000 | 14.1 | 1.000 | 0.000 | 2.7 / 2.0 / 15.9 | 1.5 | 6.7 | 5.9 | 0.984 |
| 3000 | 21.3 | 1.000 | 0.000 | 2.5 / 1.6 / 14.7 | 1.4 | 6.3 | 5.7 | 0.985 |

Each run reaches success 0.99 at update 25 (`dexhand_apple`) or 50 (the other three) and stays at or above it in
every later evaluation; the unperturbed rollout succeeds in each of those evaluations too. The object is lifted 0.262,
0.263, 0.243 and 0.242 m at update 3000.

`dexhand_apple`: the mean training reward per step is 0.945 at update 0 (0.967-0.968 at the end). The family's actions
are offsets about the reference targets, so the hand follows this clip from the start. No evaluation of the untrained
policy was run.

Median time per update 0.55, 0.76, 0.42 and 0.43 s; 26.8, 37.6, 21.1 and 21.3 training minutes for the 3000 updates
with the evaluations and checkpoints. `dexhand_apple`: compilation 13 s, peak memory of the JAX allocator 2.7 GB (the
engine's own GPU memory was not recorded), training-window termination rate at most 1e-4, no non-finite gradient row,
at most 14 worlds per update at the forward solver's iteration limit.

## Limits

At build time NablaEngine warns that the scene's 512 constraint rows are fewer than the 640 its 96 contact slots can
take, so rows beyond 512 would be dropped. Whether any were dropped in these runs was not measured.

Two objects, two hands, one clip each, three seeds: nothing here compares against another method.
