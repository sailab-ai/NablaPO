# Writing a task

A task is two objects (`nablapo.tasks.api`):

- a **TaskEnv**, which runs inside the compiled program: pure functions of one environment that the learner core
  vectorises (`reset`, `policy_obs`, `critic_obs`, `step` or `batch_step`, `reward`, `terminated`, `truncated`,
  `compact` / `restore`, `hazard_features`), its static facts (`action_dim`, `action_scale`, `action_origin`, `obs`,
  `dt`, `max_reward`, `hazard_thresholds`, `wm_state`) and its large arrays (`tables()` / `bind()`: passed into the
  compiled program as arguments instead of compile-time constants);
- a **Task**, which runs on the host: its `Config` dataclass (the `[task]` section), `build(ctx)` (the TaskEnv, its
  physics and the reset space; `ctx` holds the `batch_sizes` the learner steps and its `max_episode_steps`), its
  declared reward, termination and DR terms, `evaluator(protocol, ctx)`,
  `on_update(it, tables, outs)` (table entries for update `it`, replacing the TaskEnv's tables of the same shape, and
  a log record; called before the first update and after every update) and `policy_spec(env)`.

The observation layout (`ObsLayout`) is the proprioception history (`history_len` frames of the `history` segments),
then the `current` segments of the current step once (together the actor's history input), and the `goal` segments.

The task `State` is a NamedTuple with at least `index` (the reset-space index), `ep` (steps since reset), `prev_a`
(the previous action) and `key` (the RNG key). The core reads nothing else.

`terminated` episodes bootstrap nothing; `truncated` ones bootstrap the critic's value (by default of the state
reached, `learner.window.truncation_value`). `hazard_features` returns `[margin_k, rate_k]` for each termination test
k with threshold `hazard_thresholds[k]`; the optional termination penalty (`learner.window.term_penalty`) is computed
from them.

Optional hooks: `mirror()` (an object with `hist`, `goal` and `action` maps of the left-right mirror, and `critic`
where the task mirrors its critic input; mirroring twice is the identity) and `mirror_weight(state)` (per-env row
weight, on one env or a batch) for the learner's mirror loss (`learner.targets.mirror_loss`); the G1 tasks share
one joint mirror, `tasks.g1.model.mirror_maps`. `aux_record(state)` adds a record of every state reached to the
window records the learner's auxiliary models are fit on (`nablapo.core.aux`, `learner.aux`); their states arrive
in the tables as `aux/<name>`. `batch_step(states, actions)` (a task-owned batched step, used instead of
`vmap(step)`), `row_group(state)` with the int `row_groups` (the row group of the learner's per-group batch statistics,
`learner.window.group_stats`), `static_goals(index0, horizon)` (the encoder input along the reset space, for
`learner.window.hoist_encoder`), `select_probe(states, key)` (states whose identical leaves the per-step reset select
may skip), `action_limits` ((lo, hi) of the setpoint range in action units) with `action_shift(index)` (its per-row
shift, None for none) for `learner.targets.clip_to_range`, `survival(state, tau)` for `learner.window.fail_penalty`.
The learner keeps its own live scalars in the tables as `learner/<name>` and the deployment stream as `stream/<name>`.

`Task.on_update(it, tables, outs) -> (table updates, log record)` runs on the host. The trainer calls it once before
the first update (`it` = the first update, `outs` None) and after every update `it - 1` (`outs` that update's window
records; None after an update the WM `both` mode skips before `wm.use_after`). The returned entries are the tables of
update `it` and of everything that runs before the next call (reset pools, probes, the evaluations of the next
interval). An entry must name a table the TaskEnv declared in `tables()` (not the learner's `aux/<name>`) and keep
its shape and dtype, so the compiled update takes it as an argument without recompiling; anything else is an error.
The records merge, latest value per key, into the next log line under `task` (the joystick arm-term ramp, the
terrain level schedule).

Tasks register by name in `nablapo.tasks.registry`; installed packages add tasks through the entry-point group
`nablapo.tasks`.

A task can be composed from other tasks through this interface; the joint family (`nablapo.tasks.joint`,
docs/joint.md) is the example. Its Task holds a TrackingTask and a JoystickTask built from its own `[task]` section;
its TaskEnv holds their TaskEnvs and a per-env episode flag in its `State`, maps each joint state onto the two
families' states, runs the flagged family's functions (reset, setpoints, step finish, reward, termination,
truncation, hazard features) and selects per env; its `tables()` is the union of both families' tables, its
`on_update` merges both families' hooks, and its `evaluator(protocol, ctx)` returns the protocol family's evaluator
over that family's env, wrapped (the evaluators' `wrap` argument) so that the actor sees the joint goal.

A task whose functions act on whole batches sets `batched = True` (the core then calls them without vmap). A task that
resets itself declares a reset space of kind `"env"` and provides `batch_reset(key, n)` (and optionally
`with_age(state, ages)` for desynchronised time limits).

WM mode hooks (all on whole batches, `docs/wm.md`): `wm_layout()` (MuJoCo model, auxiliary outputs, control timestep),
`wm_vec(state)`, `wm_next(state, x, action)`, `wm_replace(state2, x)`, `wm_action(state, action)`, optional
`wm_ctx(state)` with `wm_ctx_dim`, `survival(state, tau)`, and for mirror augmentation `wm_mirror()` /
`wm_mirror_ctx(ctx)`.
