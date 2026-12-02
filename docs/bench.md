# Bench tasks (`task.family = "bench"`)

DeepMind Control Suite and Brax tasks through NablaEngine's batched environments (`nablaengine.envs`, NablaEngine >= 1.0
with `dm_control` and `brax` installed for their assets): `task.env` is a task name (`cheetah-run`,
`cartpole-swingup_sparse`, ..., `brax-ant`, `brax-halfcheetah`, `brax-hopper`, `brax-walker2d`). The task resets itself
(a pool of its reset states, refreshed every `sampler.env_reset_every` updates); actions are in policy units [-1, 1],
mapped onto the control range, with a surrogate gradient through the clamp (`task.clamp_grad`); the actor is an MLP on
the observation, normalised by the critic's running statistics (`learner.actor.input_norm`).

`configs/bench/default.toml` is the generic configuration (windows of 8 steps that continue across updates,
`sampler.start = "continue"`); `configs/bench/wm_imagine.toml` and `wm_jac.toml` are the WM examples. Evaluation:
`configs/eval/bench_nominal.toml` (the deterministic policy in the training environment, 128 episodes).

```bash
nablapo-train configs/bench/default.toml --out runs/cheetah --set task.env=cheetah-run
```

Released bench policies are directories of the policy format (`docs/policy.md`, family `mlp`, action mode
`normalized`); `tools/check_bench_policies.py` runs them in the original simulators. They are not published yet and
follow in a later release (docs/policy.md).

The suites are needed only for their assets (and for `tools/check_bench_policies.py`); in the training environment
install them without their own MuJoCo pins, e.g. `pip install --no-deps dm_control brax` plus `lxml dm-env dm-tree`.
