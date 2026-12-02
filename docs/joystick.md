# Joystick (`task.family = "joystick"`)

One policy follows velocity commands (forward and lateral velocity in the heading frame, yaw rate) on the Unitree G1
(the mjlab G1 model, `scripts/setup_menagerie.sh`; set `$MENAGERIE_DIR`). No motion data.

- **Commands** (`[task.commands]`): ranges of vx, vy and the yaw rate, shares of zero, slow-band and tiny commands,
  each held for U[`hold_steps`) control steps; optional per-segment gait multipliers.
- **Gait clock** (`nablapo.tasks.joystick.gait`): cadence and double-support share from human step statistics and a
  swing-lift table against gait speed; the phase advances while the command is nonzero.
- **Actions**: joint setpoints around the default pose, PD control at 50 Hz with 4 physics substeps.
- **Observation**: a 10-frame proprioception history and a goal of the scaled command, the clock (sin, cos) and the
  gait targets (8 values).
- **Reward**: the terms of `[task.reward]` (every weight 0 by default; formulas in `docs/configuration.md`); the arm
  terms can be ramped in over updates (`task.terms.arm_ramp`, through `Task.on_update`).
- **DR** (`[task.dr]`, `nablapo.tasks.g1.dr`): the eight generic G1 terms (pushes, PD stiffness scale, one-step action
  delay, foot friction, encoder bias, torso CoM offset, observation noise, reset noise), every term off unless a config
  turns it on.
- **Reset space**: one standing start (`kind = "library"`, one frame).
- **Mirror**: `TaskEnv.mirror()` and `mirror_weight()` (steady walking rows) for the learner's mirror loss
  (`learner.targets.mirror_loss`), and the WM mode's mirror augmentation.
- **Evaluation**: `configs/eval/joystick_grid.toml` (15 commands, no DR) and `joystick_grid_dr.toml` (the training
  DR, 16 environments per command): realized velocity against the command, and falls.

Demo: `configs/demos/joystick_early.toml` and its WM variant `joystick_early_wm.toml`.

```bash
export MENAGERIE_DIR=... XLA_PYTHON_CLIENT_PREALLOCATE=false
nablapo-train configs/demos/joystick_early.toml --out runs/joystick_s0 --set run.seed=0
```
