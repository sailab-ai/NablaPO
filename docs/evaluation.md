# Evaluation

One runner (`nablapo.eval.runner`) evaluates light checkpoints with a named, versioned protocol from `configs/eval/`
and writes a JSON result per checkpoint with provenance (library version, config hash, checkpoint hash, protocol hash,
simulator, GPU, date).

- Inside training: `[eval] protocol`, `every`, `dense_until`, `dense_every` (the same evaluator, compiled once;
  its time is not counted as training wall clock). Results: `RUN/eval_<protocol>.json`.
- After training: `nablapo-eval RUN [--protocol NAME] [--updates U ...]`; by default every light checkpoint of the
  first hour of training, every 1000 updates, and the last one.

## `lafan1_nominal_v1`

Every LAFAN1 clip once from its first frame with the deterministic actor (the Polyak average where the run keeps
one), no domain randomisation, observation or reset noise, MuJoCo Warp forward physics with 10 solver iterations and
fp32 matmuls; the action-rate term on the commanded setpoints. Metrics: `full_norm_return` (the reward summed over
each whole clip, a fall forfeiting the rest, over its maximum, averaged over clips), `failed_clips`, `alive_frac`,
`return_per_alive_step`, fall causes, the reward terms per alive step and per 10 s bin, joint errors, per-clip values.
