# Motion tracking (`task.family = "tracking"`)

One policy tracks every clip of a motion library on the Unitree G1 (the mjlab G1 model built from MuJoCo Menagerie's
G1, `scripts/setup_menagerie.sh`; set `$MENAGERIE_DIR`).

- **Data**: LAFAN1 retargeted to the G1 (non-commercial licence), downloaded by the user with
  `scripts/download_lafan1.sh`; the directory is `task.data_dir` or `$LAFAN1_G1_DIR`. Processed clips are cached under
  `$NABLAPO_DATA` (default `~/.cache/nablapo`), keyed by each source file's sha256.
- **Actions**: joint setpoints around the default pose (absolute) or around the next reference frame
  (`task.residual_action`), PD control at 50 Hz with 4 physics substeps.
- **Observation**: a 10-frame proprioception history and a goal of 10 future reference frames plus the anchor
  orientation (`task.anchor_to_decoder` feeds the latter to the decoder directly).
- **Reward**: the tracking terms of `[task.reward]`; **DR**: `[task.dr]`, every term off unless a config turns it on.
- **Reset space**: library frames in bins of `task.bin_seconds`, sampled by `[sampler]`.
- **Physics**: NablaEngine (`task.physics = "engine"`) or the patched MuJoCo Warp (`"warp"`).

Published configurations: `configs/paper/nablamimic_arxiv_v1/` and `configs/paper/nablamimic_arxiv_v2/`. Demo:
`configs/demos/tracking_lafan1.toml`. Evaluation protocols: `configs/eval/lafan1_nominal_v1.toml` and
`lafan1_nominal_origin.toml` (returns scored with the reference velocity at the body origin).

```bash
export LAFAN1_G1_DIR=... MENAGERIE_DIR=... XLA_PYTHON_CLIENT_PREALLOCATE=false
nablapo-train configs/paper/nablamimic_arxiv_v1/lafan1_residual.toml --out runs/lafan1_s0 --set run.seed=0
```
