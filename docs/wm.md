# WM mode (`[wm]`)

`wm.mode` says where a world model fit online is used in the BPTT windows:

| `wm.mode` | Forward | Backward |
|---|---|---|
| `off` (default) | simulator | simulator derivatives |
| `backward` | simulator | the world model's per-step Jacobians (`s' = sg(s'_sim) + s'_wm - sg(s'_wm)` on the model state) |
| `both` | the world model, from replay states, no resets; the task's smooth survival replaces terminations | the world model's derivatives; a direct actor step on the window objective |

The model (`nablapo.wm.models`: `it`, a structured residual model with running normalisers that follows the world model
of [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack), or `sm`, a plain MLP) is
fit online on windows of the collector's transitions (`learner.collector`), `wm.batches` steps of `wm.batch` windows of
`wm.window` steps per update, with optional left-right mirror augmentation (`wm.mirror`). A task supports the WM mode
through the hooks of `docs/tasks.md` (`wm_layout`, `wm_vec`, `wm_next`, `wm_replace`, `wm_action`, optional `wm_ctx`,
`survival`, `wm_mirror`). With `wm.mode = off` none of this is traced.
