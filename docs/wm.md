# WM mode (`[wm]`)

`wm.mode` says where a world model fit online is used in the BPTT windows:

| `wm.mode` | Forward | Backward |
|---|---|---|
| `off` (default) | simulator | simulator derivatives |
| `backward` | simulator | the world model's per-step Jacobians (`s' = sg(s'_sim) + s'_wm - sg(s'_wm)` on the model state) |
| `both` | the world model, from replay states, no resets; the task's smooth survival replaces terminations | the world model's derivatives; a direct actor step on the window objective |
| `aux` | simulator | simulator derivatives; the model is only fit (every `wm.every` updates) and plays the pre-exams and the deployment stream |

The model (`nablapo.wm.models`: `it`, a structured residual model with running normalisers that follows the world model
of [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack), or `sm`, a plain MLP) is
fit online on windows of the collector's transitions (`learner.collector`), `wm.batches` steps of `wm.batch` windows of
`wm.window` steps per update, with optional left-right mirror augmentation (`wm.mirror`). A task supports the WM mode
through the hooks of `docs/tasks.md` (`wm_layout`, `wm_vec`, `wm_next`, `wm_replace`, `wm_action`, optional `wm_ctx`,
`survival`, `wm_mirror`). With `wm.mode = off` none of this is traced.

`wm.precision = "bf16x"` runs the model's matmuls with bf16 operands and bf16 products (fp32 accumulation), so its
backward matmuls run in bf16 too; `wm.unroll` unrolls the loss over the window steps (speed only).

**Plays of the evaluated policy through the model** (`nablapo.core.wm_play`, any `wm.mode` but `off`; library reset
spaces): the deterministic EMA policy runs from clip first frames through the model with no noise and no resets.
- Pre-exams (`[wm.pre_exam]`, every `every` updates): the clips play `steps` steps; per clip the max danger ratio
  max_k (1 - margin_k / h_k) of the task's hazard features while alive, and the first failure frame. The results go to
  the exam scheduler through its hook (`Trainer.exam_hook`: `pre_exam_active(it)`, `pre_exam_margin(it)`,
  `set_pre_exam(clip_ids, danger, failed, update)`); without one a standalone table keeps them and the rounds start at
  `wm.pre_exam.start`. After every clip has a score, a round replays the clips with fused margin >= `near` plus a
  rotating 1 / `rot` of the rest.
- Deployment stream (`[sampler.stream]`): `envs` worlds play clips (probability proportional to 1 / length) `steps`
  steps per update, restarting at a new clip after a fall or a clip end. From update `start`, after `burn` advances,
  the last `share` of each update's window starts are stream worlds whose clip has a whole window left.
