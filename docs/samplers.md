# Samplers

`[sampler]` selects where episodes start and where windows start.

- **Reset samplers** over library reset spaces (frames of clips in bins of `task.bin_seconds`): `uniform` (over valid
  frames or over bins, `uniform_over`) and `std`: `mix[0]` x uniform + `mix[1]` x softmax(-`temperature` G_b / G_max)
  of each bin's running discounted return G_b + `mix[2]` x the bins' slowly moving past weights. The sampler state is
  part of full checkpoints.
- **Evaluation-guided resets** (`sampler.probe_*`): a share of the reset probability on the bins before the falls of
  periodic deterministic probe rollouts of the policy.
- **Window starts**: uniform over the filled replay (`start = "uniform"`), or each window continuing from the end state
  of the previous one (`start = "continue"`, no collector; the bench default).
- **Collector noise**: constant (`learner.collector.noise`).
