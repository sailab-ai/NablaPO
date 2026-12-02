# Motion tracking (`task.family = "tracking"`)

One policy tracks every clip of a motion library on the Unitree G1 (the mjlab G1 model built from MuJoCo Menagerie's
G1, `scripts/setup_menagerie.sh`; set `$MENAGERIE_DIR`).

- **Data**: LAFAN1 retargeted to the G1 (non-commercial licence), downloaded by the user with
  `scripts/download_lafan1.sh`; the directory is `task.data_dir` or `$LAFAN1_G1_DIR`. Processed clips are cached under
  `$NABLAPO_DATA` (default `~/.cache/nablapo`), keyed by each source file's sha256.
- **BONES-SEED** (`task.dataset = "bones_seed"`): the G1 retargets of the gated Hugging Face dataset
  `bones-studio/seed` (academic, non-commercial licence; Motion Data by Bones Studio). Accept the dataset's terms, log in
  with `hf auth login`, then `bash scripts/download_bones_seed.sh DATA_DIR [WORKERS]` downloads the pinned revision,
  checks its sha256 and converts it on the CPU (about 4 h on 48 cores; the CSVs are read from the tarball) into
  `DATA_DIR/bones_seed_raw_compact.npz` (13.7 GB) and the per-clip index `bones_seed_index.json`. The library is
  SuperMimic's filtered training set (the SONIC name filter and SuperMimic's feasibility filter: 129,418 clips,
  47,303,566 frames at 50 Hz) at the CSV's raw root height; the conversion fails unless its clip count, frame count,
  layout fingerprint and height hash equal the reported library's. Point `task.data_dir` or `$BONES_SEED_DIR` at
  `DATA_DIR`. Never redistribute the library or per-motion results.
- **Reference library on the device** (`task.library`): `full` keeps per-frame tables of every reference quantity
  (~1.3 KB per frame); `compact` keeps only qpos, qvel and the clip ends (288 B per frame; 13.6 GB for BONES-SEED) and
  computes the goal features and the anchor pose per env and the tracked bodies' states per batch with NablaEngine's
  batched kinematics (`task.ref_kinematics`; MJX without NablaEngine). Both give the same MDP up to float32 rounding
  (checked on LAFAN1: observations, reward terms and reference states agree to 2e-5). `bones_seed` needs `compact`.
  Training `configs/bones_seed_tracking.toml` needs a GPU with at least 96 GB: its JAX peak is 72.6 GB (with
  `wm.pre_exam.batch = 4096`), and MuJoCo Warp evaluation and the CUDA context add about 6 GB (measured: 85.2 GB
  in nvidia-smi with a JAX cap of 83 GB). JAX's default share of
  the device (75%, 72 GB on a 96 GB card) is below that peak, so set `XLA_PYTHON_CLIENT_MEM_FRACTION=0.85` and
  `XLA_PYTHON_CLIENT_PREALLOCATE=false` on an RTX PRO 6000 (96 GB); on larger cards the defaults work. Runs
  are not bitwise reproducible without deterministic GPU reductions.
- **Actions**: joint setpoints around the default pose (absolute) or around the next reference frame
  (`task.residual_action`), PD control at 50 Hz with 4 physics substeps.
- **Observation**: a 10-frame proprioception history and a goal of 10 future reference frames plus the anchor
  orientation (`task.anchor_to_decoder` feeds the latter to the decoder directly).
- **Reward**: the tracking terms of `[task.reward]`; **DR**: `[task.dr]`, every term off unless a config turns it on.
- **Reset space**: library frames in bins of `task.bin_seconds`, sampled by `[sampler]`. Large libraries
  (BONES-SEED) need `sampler.draw = "bins"`: one categorical draw over all frames is a float32 cumulative sum, biased
  beyond ~1M frames; the bins draw picks a block of 1024 bins, a bin in it and then uniformly one valid frame of the
  bin. Large-library sampler options, all off by default:
  - `sampler.hard_floor_q`: floors each bin's running return at a low quantile before the softmax, so a few far-tail
    bins cannot take all the return-weighted mass.
  - `sampler.probe_reprobe`: failure-set mode of the evaluation-guided probes (`sampler.probe_share`); a sweep
    re-probes the starts that fell before and walks new tiles with the rest, so a library far larger than one sweep
    keeps its known failures in focus.
  - `[sampler.exams]` (with the data collector and the bins draw): from update START a rising share of the collector
    columns are exams that play whole clips from their first frame with no time limit; a per-clip table of the exam
    margin (the episode's max danger ratio against the termination thresholds) and failure frame drives the exam
    clip queue (margin priority, training failure, uniform: `mix`), and `frontier_share` of the other resets goes to
    the frames from `frontier_win` before each failed exam's fall to the clip end. `sampler.start_exam_share` draws
    window starts from the exam columns' replay entries. Pre-exams of another subsystem feed the queue and the
    frontier through `nablapo.samplers.exams.ExamScheduler.enable_pre_exam` / `set_pre_exam`.
  - `learner.collector.warmup`: collector steps before the first update.
  The exam table and the probes' failure set are not in the checkpoint: a resumed run starts them empty.
- **Physics**: NablaEngine (`task.physics = "engine"`) or the patched MuJoCo Warp (`"warp"`).

Published configurations: `configs/paper/nablamimic_arxiv_v1/` and `configs/paper/nablamimic_arxiv_v2/`. Demo:
`configs/demos/tracking_lafan1.toml`. Evaluation protocols: `configs/eval/lafan1_nominal_v1.toml` and
`lafan1_nominal_origin.toml` (returns scored with the reference velocity at the body origin). BONES-SEED:
`configs/eval/bones_seed_full_raw.toml`, SuperMimic's benchmark on its filtered training set (every one of the 129,418
motions once from its first frame to its end, MuJoCo Warp, raw height, origin velocity; a motion fails when it meets the
training termination). It runs in length-sorted batches of `batch` envs stepped in chunks of `chunk` steps (memory
only; about 7 min per checkpoint on an RTX PRO 6000), writes the aggregates to the result JSON and the per-motion
arrays to a sidecar `.npz` beside it (`per_clip = "sidecar"`); `subset = N` scores a fixed random sample for screens.
`tools/compare_reference.py --first-below failed_clips 20` reads the first update below a failed count from a run's
evaluation results.

Learner options of the BONES-SEED recipe (each off unless a config sets it; `docs/configuration.md`):
- `learner.targets.steps_early = [M2, U]`: phased action-target regression, M2 steps per update in the first U - 1
  updates, then `learner.targets.steps` (two compiled update programs); the regression learning rate stays on the
  update clock.
- `learner.targets.clip_to_range`: targets clipped to the setpoint range in action units (with residual actions the
  range of each step's reference frame); `learner.targets.update_rms_clip = k`: each regression update tensor's RMS at
  most k x the learning rate.
- `learner.window.fail_penalty = [P, U]`: from update U the actor objective's reward is r - P (1 - c(s')), c the smooth
  survival of the simulator's next state (`fail_tau`); the critic's reward stays r.
- `learner.critic.epochs_late = [E, U]`: from update U only E critic epochs run (the skipped ones still advance the
  critic's schedule).
- `learner.optim.skip_grad_norm`, `learner.critic.skip_loss`: skip-and-count guards; a skipped update does not apply its
  actor (regression) or critic step and training goes on (`guard_skips` in the log).
- `wm.mode = "aux"` with `[wm.pre_exam]` and `[sampler.stream]`: an auxiliary world model that plays pre-exams and a
  deployment stream of window starts with the EMA policy (`docs/wm.md`); the policy keeps exact gradients.

```bash
export LAFAN1_G1_DIR=... MENAGERIE_DIR=... XLA_PYTHON_CLIENT_PREALLOCATE=false
nablapo-train configs/paper/nablamimic_arxiv_v1/lafan1_residual.toml --out runs/lafan1_s0 --set run.seed=0
```

BONES-SEED on one RTX PRO 6000 (96 GB): 35 min of training, then the same job scores the checkpoints of updates
2500-4500 on the full benchmark:

```bash
export BONES_SEED_DIR=... MENAGERIE_DIR=... XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
nablapo-train configs/bones_seed_tracking.toml --out runs/bones_s1 --set run.seed=1
```
