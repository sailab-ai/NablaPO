# Terrain family

`task.family = "terrain"` (`nablapo.tasks.terrain`): the G1 walks lanes over the tiles of a terrain source, from
proprioception and a height scan, on a NablaEngine terrain build. The demo is `configs/demos/terrain_minimal.toml`;
results in `docs/results/demos/terrain.md`.

## Terrain sources

A `TerrainSource` is a grid of tiles, one row per terrain type and one tile per level, each a lane along +x with a
flat start pad, an obstacle zone and a flat end pad. It provides

| Member | What |
|---|---|
| `geometry()` | a `Geometry`: collision boxes and heightfields for the simulator build, a material class id per box, boxes hidden from sensors (`sensor_hide`) and visual-only boxes (`visual_boxes`): the sensor scene is not necessarily the collision scene |
| `heights(xy)` | the sensor scene's top surface and slope below world points, in JAX (any device) |
| `spawn(typ, level, key)` | an episode's start point (world x, y, ground z) and heading on a tile |
| `types`, `levels`, `origin`, `params` | type names, number of levels, tile origins, the level parameter of every tile |
| `spawn_x`, `finish_x`, `half_width` | the lane facts (local coordinates) |

The basic generator (`source = "basic"`, `nablapo.tasks.terrain.generator`) has three types:

| Type | Geometry | Level parameter (first to last level) |
|---|---|---|
| `flat` | ground slab | none |
| `rough` | bumps on a 0.2 m lattice, bilinear, faded out towards the pads (a heightfield) | peak amplitude, `task.rough_range` (0.02 to 0.10 m) |
| `stairs` | `stair_steps` risers up, a landing, the same down (boxes), tread `stair_tread` | riser height, `task.stairs_range` (0.05 to 0.23 m) |

With `task.box_sink` > 0 (0.05 m by default) obstacle boxes reach that far below the ground they stand on, so no two
boxes share a face; stair boxes are nested (each spans from its riser up to the matching riser down). Other generators
register with `register_source(name, factory)` and are selected with `task.source`.

## Per-env state and hooks

The task state carries the robot (`qpos`, `qvel`, the solver warm start, body positions) and `xi`, a dict of per-env
leaves: `dr` (friction, encoder bias, CoM offset), `tile` (type, level, origin), `base` (a non-finite step was
rejected) and one dict per component (the command source, the gait clock `clock`, the height scan `scan`, extensions). The learner's reset select runs over every leaf of the
state (the task resets itself, so no leaf is skipped), and a fresh episode's `xi` is built from every component's
reset values: nothing carries over from the previous episode.

| Hook | Interface | Built in |
|---|---|---|
| Component | `fields(env)` (its leaves and shapes), `reset(env, key, state)`, `start(env, key, state)` (may replace the start qpos / qvel / warm start, e.g. with reference states), `update(env, prev, state)` after each step, `sense(env, state)` after resets, steps and restores, goal and critic features with declared `goal_segments` / `critic_segments` and their `mirror(env, name, x)`, `eval_reset`; all on whole batches | the height scan |
| Gait clock | a component (`task.clock`) with `swing(env, state)` (feet in swing, swing progress) and `gate(env, state)` (the clock reward's gate), `period`, `gate_trigger(prev_cmd, cmd)` (the event that restarts the gate count; default: the planar command differs, which in a continuous command process fires almost every step, so a start-from-standing trigger or a joystick-style floor and phase-in is a subclass), `events` (phase restarts) | `fixed`: `task.gait_period` (0.72 s) or a speed table `task.gait_period_table`, swing share `task.gait_swing`, optional gate after command changes (`task.clock_gate_steps`) and phase restart on command changes (`task.clock_reset_on_command`) |
| Command source | a component with `command(env, state)` -> (n, 3) commanded velocity [v_x, v_y, yaw rate] in the heading frame, which the rewards and the gait clock read, and the route facts `progress`, `crossed`, `off_route`; `eval_reset` sets the evaluation command | `lane`: a forward speed per episode (`task.cmd_range`) and a yaw-rate command steering to the lane centre line |
| Level schedule | per-type levels held as a traced table, `sample(env, key, n, levels)` draws training tiles, `update(levels, eval_stats)` moves the levels on the host after each evaluation inside training | `static`: no adaptation, every level open (`task.open_levels`), held-out types and levels (`task.holdout_types`, `task.holdout_levels`) never sampled for training |
| Reward term | `register_term(name, fn, weight, gate=None)`: fn(env, prev, state, action) -> (n,), optionally times a context gate; selected with `task.extra_terms` (`name` or `name:weight`) | the terms below |
| Metric | `register_metric(name, fn)`: fn(env, rollout arrays) -> dict added to the evaluation record | none |
| Evaluation scenario | `register_eval(name, EvalScenario)`: cases (name, type, level, command segments), run by a protocol with `scenario = name` | `stand_step`, `flat_steady` |

Every term is logged per update (`rew/<name>`). A term with weight 0 is not computed: the reward is bitwise that of a
task without it. Extensions register sources, commands, level schedules, components, terms and metrics by name and
select them in the config (`task.source`, `task.command`, `task.levels_schedule`, `task.components`,
`task.extra_terms`). A component's `reset` is the extra reset initialisation of an extension (for example its own
reference leaves), and its `start` may replace the start state. Resets can also draw saved start rows
(`task.start_rows`, an npz written from states with `TerrainEnv.start_rows`: robot state and tile, with share
`task.start_rows_share`); components then reset and the sensors re-run. `TerrainEnv.restart(row)` restarts an episode
from a replay row.

## Mirror

`TaskEnv.mirror()` returns the left-right mirror (reflection of the world y axis) of the policy and critic inputs and
of the actions: `hist`, `goal`, `critic`, `action` on arrays of their dims, composed per segment. Joints map onto their
counterparts with the sign of roll and yaw joints flipped (`tasks.g1.model.mirror_maps`, the same rule as the tracking
task's `wm_mirror`), angular velocity (-1, 1, -1), gravity and linear velocity (1, -1, 1), the soles swap, and each
component mirrors its own segments: the height scan's lateral axis is flipped, the yaw-rate command negated, the clock
moved half a period on (sin, cos negated). Mirroring twice is the identity. `mirror_weight(state)` (1 for every state)
and `wm_mirror` / `wm_mirror_ctx` (joint maps, the scan context flipped) serve a mirror loss and the WM mode's mirror
augmentation.

## Auxiliary models

`nablapo.core.aux.register_aux(name, init, update)` and `learner.aux = [name, ...]`: the learner fits the model once
per update on the window records (`update(state, batch, key)`; `batch["aux"]` holds `TerrainEnv.aux_record`: qpos,
qvel and the goal features of every state reached) and checkpoints its state. Reward terms read it as
`env.aux[name]` inside the window, differentiated with respect to the simulated states.

## Exteroception

`sense` runs once per batch after every reset, step and restore. The height scan queries, in one call, a 16 x 9 grid
at 0.1 m in the base's heading frame (x from -0.3 to 1.2 m, y from -0.4 to 0.4 m) and four points ahead of each sole
(0.04 to 0.24 m). The query backend is NablaEngine's terrain rays (`task.heights = "engine"`, the sensor scene of
`nablaengine.sensors.jax_rays` when it differs from the collision scene) or the source's JAX surface
(`task.heights = "source"`). Each field has its own gradient rule: `first_order` (the slope of the surface hit, zero on
flat tops) or `none` (`task.scan_grad`, `task.foot_grad`). The policy sees clip(scan - z_base + z_stand, -1, 1) x 2.

## Observations, actions, reward, episodes

- Policy input: `hist_len` (10) frames of 93-d proprioception (joint angles minus the default pose, joint velocities
  x 0.2, pelvis angular velocity x 0.5, gravity in the pelvis frame, previous action) and a goal composed of the
  components' goal segments: [speed command, yaw-rate command, gait clock sin and cos] then the 144-d height scan,
  then extension segments. Actor: MLP (`actor_family = "mlp"`).
- Actions: joint setpoints q0 + 0.25 tau_max / kp x a around the default pose; 50 Hz control on 4 x 5 ms substeps.
- Reward (`[task.reward]`, each x 0.02 s): progress along and tracking of the commanded speed, lateral speed, yaw-rate
  tracking, uprightness, base height above the ground, the gait clock (period 0.72 s, swing share 0.4, 9 cm swing
  height over the ground ahead), foot slip, posture, roll and pitch rates, action rate, energy, joint limits
  (`docs/configuration.md` lists each term's formula). The posture term (weight -0.2) pulls every joint towards the
  default pose, with per-joint weights; it is on in the demo.
- Episodes end with a fall (base less than 0.40 m above the ground, pelvis up-vector z below 0.5, or a non-finite
  step; no bootstrap) or are truncated (bootstrapped) at success (the base passes the finish line 0.4 m into the end
  pad), on leaving the lane (or terminated with `task.lane_exit = "terminate"`) and at the time limit (1.3 x the lane
  length at the lowest speed command: 715 steps).
- Start states: the default pose with small joint, position and heading noise, settled by `settle_steps` PD steps on
  a flat tile outside the grid (the nursery), placed at the tile's spawn point.
- Domain randomisation (foot friction, encoder bias, torso CoM offset, proprioception noise) is off unless the config
  turns it on (`[task.dr]`).

## Evaluation

`configs/eval/terrain_lanes.toml`: deterministic episodes spread evenly over every tile (held-out tiles included), no
DR, the mean speed command; per type and level the share that crossed (`success_by_level`) and fell
(`falls_by_level`), per type the highest level up to which every level reaches 80 % success (`level`), the overall
success, falls, progress and return, the held-out split when there is one, and the registered metrics. It runs
inside training (`[eval] protocol`, `every`).

Scenario protocols (`scenario = <name>`) run scripted commands on chosen tiles for a fixed number of steps:
`terrain_stand_step` (first flat tile, 1 s zero command then a step to 0.5 / 0.75 / 1.0 m/s for 4 s) and
`terrain_flat_steady` (0.3 / 0.6 / 1.0 m/s for 5 s), each with falls and per segment the forward speed and its error
after the segment's first second. Metric callbacks receive, at the control rate, qpos, qvel, the command, alive, foot
contact (sole within 2 cm of the ground under it) and the poses of the pelvis, torso, hands and feet.

The scenarios are an example of the evaluation hook, not part of the minimal demo's task: the demo trains on lane
commands from 0.5 to 1.0 m/s (`task.cmd_range`) and is not trained on zero or slow commands, so on a zero command it
keeps walking. Training for zero and slow commands needs a standing rule in the clock (both feet in stance and the
phase held below a command speed of about 0.1 m/s) and a command process with stops and starts inside an episode;
without both a policy learns to march in place. Both belong to an extension (a clock subclass and a command source).

## WM mode

The task supports `wm.mode = "backward"` and `"both"`: the model state is [qpos, qvel], its context the height scan
relative to the base (without gradient); after a model step the body positions, the newest proprioception and the
sensors are recomputed from the model state. `survival` is the smooth version of the fall tests.
