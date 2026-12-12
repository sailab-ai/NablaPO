# Dexterous-hand object tracking (`task.family = "dexhand"`)

One floating hand and one free object follow a reference clip of hand and object motion: reach, grasp, lift.

- **Data**: retargeted hand-object clips with their MuJoCo scenes, read from the directory `task.data_dir` or
  `$DEXHAND_DIR`, in the layout of the retargeted dataset of [SPIDER](https://github.com/facebookresearch/spider)
  (Hugging Face dataset `retarget/retarget_full`). `scripts/download_dexhand.sh [DIR]` fetches the demos' clips from
  it at a pinned revision (`1bb88b0`) and checks their 88 files (the trajectories, the scenes and the meshes the
  scenes load, 20 MB) against `scripts/dexhand.sha256`; other clips of the dataset are fetched by the user into the same
  layout. The dataset card declares the Apache License 2.0 and states that the upstream datasets and the third-party
  robot and object assets keep their own terms; it names none for the sources of the demos' clips, so the user checks
  that their use is covered (SPIDER's code is CC BY-NC 4.0). Nothing of the dataset is in this repository.
  A clip is the directory `task.clip` under it: its `trajectory_kinematic.npz` holds `qpos` (n, nq), the kinematic
  trajectory in the scene's coordinates; its parent directory holds the scene `scene.xml` and `task_info.json`, whose
  `ref_dt` is the trajectory's frame time. The clip is resampled to 50 Hz (linear; the object's quaternion
  spherically), its last pose is held for 0.5 s, and velocities are central differences. The run record holds the
  sha256 of the three files.
- **Scene**: the clip's own: a hand whose palm moves on three slides and three hinges, the finger hinges, all with
  position actuators, then the object on a free joint; contacts are the scene's explicit pairs (hand-object,
  object-floor). The physics model is that scene without mocap bodies and visual geoms (bodies keep their compiled
  mass and inertia), with 10 ms steps, the implicitfast integrator and `task.solver_iterations = 20`, converted for
  NablaEngine's forest engine (`nablaengine>=1.0.5`). The scene names the object's body `right_object`, the palm's
  site `right_palm` and the fingertip sites `right_<finger>_tip` (`nablapo.tasks.dexhand.scene`); a scene of another
  shape is an error naming what is missing. The task steps the whole batch itself (`batch_step`). A world whose step
  is non-finite keeps its previous state with zero velocity and warm start and ends its episode.
- **Actions**: one per hand joint, squashed (`task.squash`, default tanh) and scaled (`task.palm_translation_scale`
  0.03 m, `task.palm_rotation_scale` 0.3 rad, `task.finger_scale` 0.4 rad): offsets of the position targets about the
  next reference frame's pose, clipped to the joint ranges; position control at 50 Hz with 2 physics substeps.
- **Observation**: the current step only (no history): joint positions, a tenth of the joint velocities, the
  fingertips about the palm in the palm's frame, the palm's rotation, the object's pose and velocity in the palm's
  frame and the previous squashed action. Goal: for each of the next `task.goal_frames` (5) reference frames, its
  joints minus the hand's, its object position minus the object's and its object rotation in the object's frame. The
  critic sees both. With 12 finger joints the widths are 90 and 135.
- **Reward** (`[task.reward]`, each term times the control timestep): exponential kernels of the keypoint (palm and
  fingertip sites), finger-joint, palm-rotation, object-position and object-rotation errors, an action-rate penalty
  and a target-rate penalty (off by default). The defaults are recommended values for grasp-and-lift clips, not a
  published definition of the task.
- **Termination**: the object or the palm site farther than `task.termination.object_pos` / `palm` (0.15 m) from the
  reference; truncation at the clip's last frame. `learner.window.max_episode_steps` stays the core's time limit (500
  by default, as in the other families); a limit that ends every training episode before the clip's last frame (fewer
  steps than from the latest start frame to the last frame) is an error naming the key. Each demo sets it to its
  clip's steps (101 or 85).
- **Start states** (`[task.reset]`): the reference pose at a start frame (`frames`: the first frame, the frames before
  the object leaves its rest pose, or all), inside the joint ranges, at rest or at the reference velocities; training
  perturbs the joints (normal, 0.02) and the object's horizontal position (uniform, 5 mm).
- **Evaluation** (`configs/eval/dexhand_nominal.toml`): the deterministic actor over the whole clip from its first
  frame, one rollout from the unperturbed start (`nominal`) and 256 from perturbed starts. Success: no termination and
  the object within `task.success.final_object_pos` (5 cm) of its last reference position. Errors are means over the
  clip's frames and the rollouts.

The engine's contact-gradient surrogates (`task.engine_cone_mu`, `task.engine_impulse_clip`; NablaEngine's
`docs/api.md`) are off by default.

## Demos

One learner (that of the HOI box demo with exact gradients, 32-step windows and an MLP actor) on four clips: two
objects, each retargeted to two hands. `dexhand_apple.toml` holds the settings; the others take them with their clip.
Results: `docs/results/demos/dexhand.md`.

| Config | Hand | Clip |
|---|---|---|
| `configs/demos/dexhand_apple.toml` | 12 finger joints (XHand) | an apple, grasped and lifted 26 cm; 102 frames at 50 Hz |
| `configs/demos/dexhand_apple_allegro.toml` | 16 finger joints (Allegro) | the same apple clip |
| `configs/demos/dexhand_oakink.toml` | 12 finger joints (XHand) | object A01002 of OakInk, grasped and lifted; 86 frames at 50 Hz |
| `configs/demos/dexhand_oakink_allegro.toml` | 16 finger joints (Allegro) | the same OakInk clip |

```bash
bash scripts/download_dexhand.sh data/dexhand
export DEXHAND_DIR=$PWD/data/dexhand XLA_PYTHON_CLIENT_PREALLOCATE=false
nablapo-train configs/demos/dexhand_apple.toml --out runs/dexhand_apple_s0
```

Evaluation runs inside training (`eval_dexhand_nominal.json` in the run directory). `nablapo-eval` and
`nablapo-export-policy` build `enc_dec` actors and do not read this family's `mlp` actor.
