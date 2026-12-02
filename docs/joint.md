# Joint joystick + motion tracking (`task.family = "joint"`)

One policy follows velocity commands and tracks the clips of a motion library (LAFAN1 on the G1). The family is
composed from the joystick and tracking families through the task interface; it adds no reward terms of its own.

- **Episode type**: each reset draws a per-env flag `mode`, a joystick episode with probability
  `task.joystick_share`, else a tracking episode. Every function of an episode is its own family's: reset (standing
  start or the reset sampler's clip frame), the setpoints of the action, the step, the reward, termination,
  truncation (clip end) and the hazard features of the termination penalty.
- **Physics**: one batched backend call per control step on the setpoints of each env's family (the joystick
  family's PD-gain scale and action delay in joystick episodes; default pose or, with
  `task.tracking.residual_action`, the next reference frame plus the scaled action in tracking episodes).
- **Observation**: the families' common proprioception history and the goal `[tracking goal, joystick goal, mode]`
  (686 + 8 + 1 values), the other family's part zero. The critic input is both families' critic inputs, the other
  family's part zero, and the mode.
- **Reward**: the tracking family's terms (`[task.tracking.reward]`, code defaults its published weights) in tracking
  episodes and the joystick family's terms (`[task.joystick.reward]`, every weight 0 by default) in joystick
  episodes. Logs list every term as `tracking/<term>` and `joystick/<term>`.
- **DR** (`[task.dr]`): the eight generic G1 terms. Tracking episodes apply the terms of the tracking family's step
  (friction, encoder bias, CoM offset, observation and reset noise), joystick episodes all eight.
- **Reset space**: the tracking family's clip frames, then one index in a bin of its own that the reset sampler never
  draws; joystick episodes carry it, so their returns do not enter the clip bins' statistics of the return-weighted
  reset sampler.
- **Per-update hooks**: `Task.on_update` merges both families' hooks (the joystick arm-term ramp).
- **Mirror**: the joystick mirror on the joystick part of the goal; the mirror loss uses steady joystick rows only.
- **Row groups**: `TaskEnv.row_group` is the episode type (`row_groups = 2`). With `learner.window.group_stats` the
  learner takes the batch statistics of the cotangent clip and of the action-target step (median and RMS) over each
  episode type's rows instead of the whole batch.
- **Evaluation**: a protocol of family `tracking` (`configs/eval/lafan1_nominal_origin.toml`) runs the tracking
  evaluator on tracking episodes, one of family `joystick` (`joystick_grid`, `joystick_grid_dr`) the joystick
  evaluator on joystick episodes; in both the actor sees the joint goal (`nablapo.tasks.joint.env.FamilyView`). One
  run lists both in `[eval]`.

Config layout: the shared physics and termination options at the top of `[task]`, the tracking family's data,
action and reward options in `[task.tracking]`, the joystick family's commands, term parameters and reward weights in
`[task.joystick]`, and `[task.dr]`. `nablapo.tasks.joint.config.tracking_config` and `joystick_config` give the two
families' configs.

Demo: `configs/demos/joint_joystick_lafan1.toml` (the joystick demo's learner with `mup_silu_layernorm` and
`learner.window.group_stats`; results: `docs/results/demos/joint.md`).
Its weights are not released: every weight of the joint actor is trained on the motion data.

```bash
export MENAGERIE_DIR=... LAFAN1_G1_DIR=... XLA_PYTHON_CLIENT_PREALLOCATE=false
nablapo-train configs/demos/joint_joystick_lafan1.toml --out runs/joint_s0 --set run.seed=0
```
