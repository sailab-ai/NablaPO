# HOI family and the box demo

Library 0.1.0.dev0 on NablaEngine 1.0.2, one RTX PRO 6000 Blackwell per run, seed 0, evaluation
inside training (`configs/eval/hoi_box_nominal.toml`, actor EMA, every 100 updates, 256 environments from the clip's
first frame with the start-state perturbation). Clip: OmniRetarget `sub12_largebox_036_original` (657 frames at 50 Hz:
walk to the 2 kg box, lift it about 1 m, carry it).

## Data and scene checks

- The converter (`nablapo.tasks.hoi.motion`) on the raw OmniRetarget file gives the same 50 Hz qpos and qvel as an
  independent preprocessing of the clip (maximum difference 0).
- Reference contact labels (11 robot geoms against the box, distance < 3 cm): 99.99% of the frame-geom entries agree
  with the independent preprocessing; distances differ by at most 0.45 mm.
- Start frames: 261 of 657 (no robot geom within 5 mm of the reference box, the clip's last two frames left out).

## `configs/demos/hoi_box.toml` (exact gradients)

| Update | Training min | Success (strict) | No fall | Object error mean / max (m) | Max orientation error (deg) | Return |
|---|---|---|---|---|---|---|
| 500 | 4.6 | 0.000 | 0.082 | 0.330 / 1.262 | 39.4 | 0.662 |
| 900 | 8.0 | 0.000 (position only 0.996) | 0.996 | 0.047 / 0.168 | 84.2 | 0.900 |
| 1200 | 10.4 | **0.980** | 0.992 | 0.020 / 0.051 | 25.5 | 0.934 |
| 1600 | 13.6 | 0.980 | 0.984 | 0.020 / 0.078 | 15.5 | 0.945 |
| 2000 | 16.8 | 0.020 | 0.648 | 0.071 / 1.059 | 161.8 | 0.899 |
| 2400 | 20.1 | 0.984 | 0.984 | 0.018 / 0.080 | 12.9 | 0.960 |
| 3000 | 24.9 | 0.980 | 0.984 | 0.018 / 0.086 | 13.9 | 0.963 |

Success: no fall, and at every step the box position error < 0.2 m and its orientation error < 30 deg. The first
evaluation with success >= 0.9 is at update 1200 (10.4 training minutes). Of the 19 evaluations from update 1200 on,
14 are at 0.97-0.99. The other five drop: update 1500 (0.035) and updates 2000-2300 (0.000-0.059), with the box
tipped over (maximum orientation error 134-177 deg); see "Success dips" below. 0.48 s / update, peak GPU memory
26.6 GB, compilation 26 s.

## Second run, 6000 updates

The same config with `run.updates = 6000` (48.5 training minutes, two resumed one-hour jobs).

| Update | Training min | Success (strict) | No fall | Object error mean (m) | Max orientation error (deg) | Return |
|---|---|---|---|---|---|---|
| 1200 | 10.5 | **0.965** | 0.980 | 0.027 | 25.9 | 0.921 |
| 1600 | 13.7 | 0.039 | 0.324 | 0.134 | 166.2 | 0.850 |
| 2000 | 16.9 | 0.008 | 0.992 | 0.036 | 173.3 | 0.938 |
| 2200 | 18.4 | 0.992 | 0.992 | 0.017 | 19.7 | 0.957 |
| 3000 | 24.8 | 0.969 | 0.973 | 0.021 | 13.6 | 0.954 |
| 4600 | 37.4 | 0.992 | 0.992 | 0.015 | 12.7 | 0.970 |
| 6000 | 48.5 | 0.957 | 0.961 | 0.019 | 13.9 | 0.947 |

The first evaluation with success >= 0.9 is again at update 1200 (10.5 min). The dips come back in the same window:
updates 1500-1700 (0.645 / 0.039 / 0.414) and 2000-2100 (0.008 / 0.172). From update 2200 to 6000, all 39
evaluations are at 0.92-0.99; after update 4700 success eases from 0.98-0.99 to 0.95-0.96.

## Success dips

Per-step records of the evaluation rollout (256 environments, the protocol's perturbation) for the light checkpoints
(actor EMA) of both runs. "Tipped" means the box orientation error exceeds 30 deg at some step while the robot is
up. Box height is shown with the reference height at the first tipping frame. The reference lifts the box above
+0.1 m at frame 357 and holds it there to the clip's end (frame 656).

| Run, update | Success | Tipped | Env 0 (no perturbation) tipped | First tipping frame (10 / 50 / 90 %) | Box z / reference z at tip (m) | Hand-object force at tip (N) | Fell |
|---|---|---|---|---|---|---|---|
| first, 1500 | 0.035 | 0.96 | yes | 535 / 537 / 541 | 1.03 / 1.03 | 49 | 0.25 |
| first, 2000 | 0.020 | 0.98 | yes | 563 / 609 / 627 | 1.10 / 1.02 | 18 | 0.35 |
| first, 2250 | (0.00 at 2200 and 2300) | 1.00 | yes | 557 / 558 / 559 | 1.08 / 1.06 | 17 | 1.00 |
| rerun, 1500 | 0.645 | 0.33 | no | 527 / 547 / 563 | 1.05 / 1.03 | 16 | 0.14 |
| rerun, 1750 | (0.41 at 1700) | 0.37 | no | 559 / 573 / 624 | 1.15 / 1.07 | 31 | 0.28 |
| rerun, 2000 | 0.008 | 0.98 | yes | 621 / 624 / 630 | 1.00 / 0.99 | 26 | 0.01 |
| first, 1250 / 1750 / 2500 / 3000; rerun, 2250 / 4500 / 6000 | 0.95-0.99 | 0.004-0.031 | no | 54-312 | 0.19 / 0.19 (on the floor) | 0 | 0.004-0.039 |

- In the dips the policy itself turns the box over. It happens while carrying it at the reference height, 3.4-5.5 s
  into the hold (frames 527-630 of 657). The robot is in contact with the box just before (0.98-1.00 of
  the tipped environments), the box is off the floor, and the hand-object normal force at that moment is 16-49 N.
  In most dip checkpoints the unperturbed environment 0 tips too, and the robot usually stays up afterwards (the box
  turns in its hands; falls follow in 1-35% of the environments, or in all of them at update 2250 of the first run).
  So it is not a start-state or reset effect.
- The failures that remain outside the dips are of a different kind: in 0.4-3% of the environments the box tips
  over at frames 54-312, on the floor, before the pick-up (no hand force). The robot knocks it during the approach.
- The training statistics show nothing at the dips: the window termination rate stays below 1e-4, and the
  orientation reward share is flat (0.0675-0.0686 of the maximum per step from update 1390 to 2590). Start frames
  exclude every frame where a robot geom is within 5 mm of the reference box, which leaves 261 of 657 (the hands are
  labelled in contact in about 60% of the clip), so the late hold is reached mostly by long episodes from earlier
  frames. A late-hold failure
  therefore shows up in the full-clip evaluation before the training windows see much of it.
- It does not come back late in training: no dip from update 2200 to 6000 in the rerun (39 evaluations, all >= 0.92),
  nor from 2400 to 3000 in the first run. Both runs dip in the same update window (1500-2300), early in the
  learning-rate cosine (it runs from update 1000; the boost ends at 800). The cause inside that window, and
  whether more seeds dip there too, is not analysed.

## `configs/demos/hoi_box_wm.toml` (WM mode, backward), 0.5 h budget

The WM variant compiles and trains: 2660 updates in 30 training minutes (0.67 s / update, peak 30.2 GB, compilation
86 s). The world model's one-step normalised error at the end is 0.084 (0.14 / 0.20 at steps 2 / 3 of its 8-step
windows). It does not learn the task in this budget: every evaluation has no environment that survives the clip (alive fraction 0.08-0.21 of
the clip; success 0, return 0.06-0.15; training reward 0.56 of the maximum per step at the end).

## Contact starts, 3000 updates per run

`task.contact_starts`: frames where the reference robot touches the box become start frames when no contact-feature
pair of the reference is more than `tol` inside the box and a settle check passes (4 substeps from the reference
state with zero action and the box held at its reference pose; the robot-box penetration must stay at most 3 cm and
no robot velocity may change by more than 2 m/s or rad/s). In the hold frames the reference hands are 1.3-2.9 cm
inside the box model (10th to 90th percentile of the deepest pair), so the 5 mm default tolerance admits 2 more
frames (263 of 657). With a 3 cm tolerance, 374 frames are candidates and 284 pass the settle check: 545 of 657 start
frames. On the clear frames the same settle check gives velocity changes of 0.95 / 1.43 / 3.50 (50th / 90th
percentile / max), against 1.42 / 2.66 / 5.19 on the candidates.

Late-carry tip-over: the share of the 256 evaluation environments in which the box orientation error first exceeds
30 deg at frame 357 or later (the reference holds the box up from frame 357), over the light checkpoints 1250-3000
(every 250).

| Run | Start frames | First >= 0.9 strict success | Min over updates 1200-3000 | Updates < 0.8 (1200-3000) | Late-carry tip-over, max over checkpoints | Success at 3000 |
|---|---|---|---|---|---|---|
| contact starts, seed 0 | 545 | update 300 (2.7 min) | 0.977 | none | 0.000 | 1.000 |
| contact starts, seed 1 | 545 | update 400 (3.6 min) | 0.980 | none | 0.004 (update 2250) | 1.000 |
| current filter, seed 1 | 261 | update 1500 (12.9 min) | 0.000 | 1200, 1300, 1400, 1700 | 0.867 (update 1250) | 1.000 |
| current filter, seed 0 (first run) | 261 | update 1200 (10.4 min) | 0.000 | 1500, 2000-2300 | 0.96-1.00 (updates 1500, 2000, 2250) | 0.980 |
| current filter, seed 0 (rerun) | 261 | update 1200 (10.5 min) | 0.008 | 1500-1700, 2000, 2100 | 0.33-0.98 (updates 1500, 1750, 2000) | 0.969 |

All runs on one RTX PRO 6000 at 0.48 s / update. For the seed-0 runs with the current filter the tip-over shares are
the tipped shares of "Success dips" above (the 10th percentile of the first tipping frame is 527 or later there). From the first crossing on, every
evaluation of the contact-start runs is at or above 0.9 (28 and 27 evaluations). The current filter dips on seed 1
too, earlier (updates 1200-1700), with the same late-carry tip-over. With contact starts the late hold is part of the
start distribution, and the dips are gone on both seeds while the first crossing comes 3-4x earlier in updates.
Contact starts are the demo default from this commit (`configs/demos/hoi_box.toml`).

## Box geometry and the contact-start tolerance

The scene's box is the oriented bounding box of the dataset's `models/largebox/largebox.obj` (13551 vertices; the
URDF places the mesh at the object frame with scale 1 and no offset). In the box's own axes the mesh vertices reach
exactly its half sizes (0.1689 / 0.1623 / 0.1817 m, no vertex outside), so the box is not larger than the mesh along
any axis and was left unchanged. The mesh is a scanned box with rounded edges: its vertices lie 3.4 / 7.2 / 20.8 mm
inside the box surface (10th / 50th / 90th percentile of the distance), and its axis-aligned bounds (0.471 x 0.459 x
0.408 m) are not a box fit since its faces are not aligned with the mesh frame.

Deepest robot-box pair of the reference in the hold (frames 357-656; the 11 contact-feature geoms sampled along
their axes), 10th / 50th / 90th percentile and maximum:

| Object model | Penetration (mm) | Frames with every pair at least 5 mm out | Frames with at most 5 mm penetration |
|---|---|---|---|
| the scene's box | 12.3 / 20.5 / 29.5 / 33.3 | 261 | 263 |
| the mesh's convex hull | 0.9 / 6.4 / 8.9 / 22.7 | 276 | 351 |

The reference grips the rounded mesh near its vertical edges, where the box primitive extends further. A box
primitive cannot follow the rounded edges, and the mesh-matched geometry still leaves the hold penetration above
5 mm (median 6.4 mm against the mesh itself), so the second case applies: the demo keeps the 3 cm tolerance
(`configs/demos/hoi_box.toml`, commented as the reference contact slack of this clip with these percentiles) and the
code default stays 5 mm. Start frames: 261 without contact starts, 263 at 5 mm, 545 at 3 cm. The box geometry did not
change, so the contact-start runs above stand without a rerun.
