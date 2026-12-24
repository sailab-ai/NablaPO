# Demos

Each demo is a config in `configs/demos/` (some with a WM variant: the same task with `[wm] mode = "backward"`), a
page of its task family and a validation run in `docs/results/`. A demo is a minimal example of its task's interface; settings
that no public paper states use generic defaults.

| Demo | Config | Task family | Results |
|---|---|---|---|
| Motion tracking: one policy for all LAFAN1 clips | `tracking_lafan1.toml` | [tracking.md](tracking.md) | [results/lafan1_v2](results/lafan1_v2/README.md) (its paper configuration `configs/paper/nablamimic_arxiv_v2/lafan1_tracking.toml`; the demo runs it on NablaEngine's forest engine) |
| Joystick, early version: velocity commands with the generic G1 DR on | `joystick_early.toml`, `joystick_early_wm.toml` | [joystick.md](joystick.md) | [results/demos/joystick.md](results/demos/joystick.md) |
| Joint joystick + motion: one policy for commands and LAFAN1 clips | `joint_joystick_lafan1.toml` | [joint.md](joint.md) | [results/demos/joint.md](results/demos/joint.md) |
| Multi-terrain, minimal: flat, rough and stairs over levels, height scan | `terrain_minimal.toml` | [terrain.md](terrain.md) | [results/demos/terrain.md](results/demos/terrain.md) |
| HOI box: lift and carry a 2 kg box along an OmniRetarget clip | `hoi_box.toml`, `hoi_box_wm.toml` | [hoi.md](hoi.md) | [results/demos/hoi.md](results/demos/hoi.md) |
| Dexhand: a floating hand grasps and lifts an object along one clip (two objects, each on two hands) | `dexhand_apple.toml`, `dexhand_apple_allegro.toml`, `dexhand_oakink.toml`, `dexhand_oakink_allegro.toml` | [dexhand.md](dexhand.md) | [results/demos/dexhand.md](results/demos/dexhand.md) |
| Bench: DeepMind Control and Brax tasks | `configs/bench/default.toml`, `wm_imagine.toml`, `wm_jac.toml` | [bench.md](bench.md) | [results/bench](results/bench/README.md) |

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
nablapo-train configs/demos/<demo>.toml --out runs/<demo> [--set run.seed=1]
```

Evaluation runs inside training on the demo's protocol (`[eval] protocol`, `configs/eval/`); `nablapo-eval RUN`
evaluates saved checkpoints again.
