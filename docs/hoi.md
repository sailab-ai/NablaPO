# Humanoid-object interaction (`task.family = "hoi"`)

The G1 (all 29 joints, the mjlab model of the tracking family) and one free box object follow a reference clip of
robot and object motion.

- **Data**: the robot-object clips of OmniRetarget (Hugging Face dataset `omniretarget/OmniRetarget_Dataset`,
  `robot-object.zip`, MIT licence; the motions are retargeted from OMOMO), downloaded and unpacked by the user with
  `scripts/download_omniretarget.sh`; the directory is `task.data_dir` or `$OMNIRETARGET_DIR`, the clips are
  `task.clips` (file stems). Clips are resampled to 50 Hz and cached under `$NABLAPO_DATA`, keyed by each file's
  sha256.
- **Scene**: the G1 and a box primitive with a free joint (OmniRetarget's `largebox` as the minimum-volume oriented
  box of its mesh, 2 kg by default), with contact pairs between the box and the floor and between the box and every
  robot collision geom; NablaEngine's forest engine (`nablaengine>=1.0.2`) with its contact output. The task steps
  the whole batch itself (`batch_step`). Physics options of the hoi family that differ from the tracking family's:
  `task.solver_iterations = 5` (tracking 10), `task.engine_normal = 0` (exact self-contact normal; tracking 3) and
  `task.engine_clamp_kv = 1` (exact damping of force-clamped actuators; tracking 0). A world whose step is non-finite
  keeps its previous state with zero velocity, warm start and contact forces and ends its episode.
- **Actions**: joint setpoints around the default pose, or around the next reference frame (`task.residual_action`);
  PD control at 50 Hz with 4 physics substeps.
- **Contact features** (`HoiEnv.contact_features`): for each pair of a robot geom of `task.contact.geoms` and a
  source of `task.contact.sources` (the object, the floor): signed distance, normal, the normal force of the last
  step and the in-contact indicator (distance below `task.contact.label_dist`). Observations, reward and termination
  read them. The reference contact labels are the same indicator on the reference.
- **Observation**: a 10-frame proprioception history, followed by the actor blocks of the current step
  (`task.obs.actor`), and the goal blocks (`task.obs.goal`, the encoder input). The critic sees the clean
  proprioception, every goal and actor block and `task.obs.critic`. Built-in blocks: `object_pose`, `object_vel`,
  `contact_dist`, `object_force` (actor), `ref_frames`, `anchor_ori`, `ref_object`, `ref_contacts` (goal),
  `task_state` (critic); no block is required.
- **Reward**: the tracking terms of the tracking family, contact matching against the reference labels, object
  position and orientation tracking (`[task.reward]`); registered reward hooks (`task.reward.hooks`). The default
  weights, `object_pos_std` and `object_ori_kernel` are recommended values for box push and lift clips (the box demo
  uses them); a config may override any of them.
- **Termination**: robot fall (height and tilt), object position error and tilt (per clip; 0 turns a test off),
  optionally missing
  required contacts (`task.termination.contact_absence`), non-finite physics; truncation at the clip end.
- **Reset space**: the clip frames, without frames where a robot geom is within `task.contact.reset_min_dist` of the
  reference object and without each clip's last two frames, in bins of `task.bin_seconds`; the start state of a frame
  comes from the start sampler `task.start` (`clip`: the reference state and the scene's object). With
  `[task.contact_starts]`, frames where the reference robot touches the object are admitted too, when no contact
  pair of the reference penetrates the object deeper than `tol` and a settle check passes (a few physics substeps
  from the reference state with zero action and the object held at its reference pose; the remaining robot-object
  penetration and the change of the robot's velocities must stay below their bounds). The start state is still the
  reference state.
- **Success** (evaluation, `configs/eval/hoi_box_nominal.toml`): per clip, the deterministic actor from the clip's
  first frame in 256 environments with the start-state perturbation; an environment succeeds when it does not fall
  and the object's position and orientation errors stay below `task.success.object_pos` and
  `task.success.object_ori_deg` at every step. Success, the object reward terms and the object termination tests read
  the reference object trajectory of the clip.

## Hooks

Extensions plug in through these registration functions (`nablapo.tasks.hoi`); configs name what they register.

| Hook | Registration | Config |
|---|---|---|
| observation blocks | `register_block(name, Block(dim, fn, help))`; `fn(env, states) -> (B, dim)` | `task.obs.actor`, `goal`, `critic` |
| start-state samplers | `register_start(name, sample)`; `sample(env, key, frame, noise) -> (qpos, qvel, ObjectSpec)` | `task.start` |
| reward hooks | `register_reward_hook(name, fn)`; `fn(env, prev, state, action, terms) -> terms` | `task.reward.hooks` |
| survival factors | `register_survival_factor(name, fn)`; `fn(env, state, tau) -> (B,)` | `task.termination.survival_factors` |
| backward surrogates | `register_backward_surrogate(name, fn)`; `fn(env, state, exact) -> smooth`, `(B, P)` | `task.contact.backward_surrogate` |

The object's geometry (`ObjectSpec`: half sizes, centre and axes in its body frame, and a per-face class id) is an
array of the task state (default: the scene's box, read through NablaEngine's `ObjectGeometry`); the contact features
use it. The physics box, the reference labels and the start frames are built once from the scene's box, so a start
sampler must return that geometry (`HoiTask.build` checks it and raises otherwise). Per-world object geometry in the physics, the labels and the start frames is not supported yet.

**Analytic backward surrogates.** The in-contact indicator of the contact features is a step function of the signed
distance, so its exact derivative is zero almost everywhere. A backward surrogate keeps the exact forward values and
takes the derivative from a different, more tractable analytic function of the state: with
`task.contact.backward_surrogate = "<name>"`, the indicator is `exact_forward(exact, smooth)` with
`smooth = fn(env, state, exact)` of the same shape, which returns `exact` bitwise in the forward and the derivative
of `smooth` in the backward (and in forward mode); `nablapo.tasks.hoi.env.exact_forward` is a `jax.custom_jvp`, so no
rounding of a straight-through sum reaches the forward values. Every reader of the indicator (observations, the
contact reward, the contact-absence count) sees the exact values. Empty (the default) is off: the exact indicator
alone, with zero derivative. The library ships no surrogate. Parameters that change during
training (a width, a temperature) are task tables that the surrogate reads from `env` and that `Task.on_update`
replaces (docs/tasks.md).

The engine's own contact-gradient surrogates (`task.engine_cone_mu`, `task.engine_impulse_clip`; NablaEngine's
`docs/api.md`) are off by default.

## Demo

`configs/demos/hoi_box.toml`: the lift clip `sub12_largebox_036_original` (13 s: walk to the box, lift it about 1 m,
carry it) with the learner of the tracking demo, exact gradients and contact starts with a 3 cm tolerance (545 of 657
frames are start frames; 261 without contact starts, 263 with the 5 mm default tolerance); `configs/demos/hoi_box_wm.toml`: the same with
the WM mode (backward). The world model's state is the robot state, the object position and the object's rotation
vector relative to the clip's first object orientation; a model step has no contact output, so in `wm.mode = both`
windows the contact forces and flags of the previous state carry over. Results: `docs/results/demos/hoi.md`.

```bash
bash scripts/download_omniretarget.sh data/omniretarget
export OMNIRETARGET_DIR=data/omniretarget MENAGERIE_DIR=... XLA_PYTHON_CLIENT_PREALLOCATE=false
nablapo-train configs/demos/hoi_box.toml --out runs/hoi_box_s0
```
