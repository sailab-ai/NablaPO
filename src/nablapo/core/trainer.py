"""The trainer: builds the learner from a resolved Config and a task, and runs the update loop.

Every update:
  - the data collector (learner.collector) takes 1/utd steps on average with the noisy current policy and the reset
    sampler, writing its states into the FIFO replay;
  - learner.num_envs BPTT windows of learner.window.horizon steps start from states drawn uniformly from the filled
    replay (without a collector: from the previous windows' end states) and run through the differentiable simulator;
  - the actor is updated from the window: PODS-style action targets (learner.targets) or one Adam step on the window
    gradient;
  - the critic is fit on the window's TD(lambda) targets; the critic-input normaliser and the reset sampler update.
Outputs in run.out: config.resolved.toml, config.json, log.jsonl, ckpt/actor_<update>.npz (light checkpoints, every
run.ckpt_every updates) with policy_spec.json, ckpt/full_<update>.npz (the newest full checkpoint), DONE, DIVERGED or HALTED.
"""

import json
import os
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import checkpoint, collector, critic as critic_mod, ema as ema_mod, targets as targets_mod
from .optim.adam import adam
from .optim.muon import muon, mup_scale
from .schedules import critic_floor, lr_schedule, policy_schedule
from .tree import ema_update, skip_mask
from .windows import batched, make_window


def jax_setup():
    """Persistent compilation cache ($NABLAPO_JAX_CACHE, else <$XDG_CACHE_HOME or ~/.cache>/nablapo/jax; no effect on
    results) and fp32 default matmuls (the networks choose their own precision)."""
    d = os.environ.get("NABLAPO_JAX_CACHE") or str(Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
                                                   / "nablapo" / "jax")
    Path(d).mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", d)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 2.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
    jax.config.update("jax_default_matmul_precision", "highest")


def task_update_step(task, declared, k, tables, outs, task_log):
    """One Task.on_update call of the trainer: (tables, task_log) after it.

    Task.on_update(k, tables, outs) -> (table updates, log record) is called before the first update (k = the first
    update, outs None) and after each update k - 1 (outs its window records; None after an update the WM `both` mode
    skips): the returned entries are the tables of update k and of everything before the next call. An entry must name
    a declared task table (`declared`: the keys of TaskEnv.tables(), not the learner's "aux/<name>") and keep its shape
    and dtype, so the compiled update takes it as an argument without recompiling. The record merges (latest value per
    key) into `task_log`, written to the next log line under "task"."""
    upd, rec = task.on_update(k, tables, outs)
    for name, v in (upd or {}).items():
        if name not in declared:
            raise ValueError(f"Task.on_update: {name!r} is not a declared task table ({sorted(declared)})")
        old = tables[name]
        if np.shape(v) != np.shape(old) or jnp.result_type(v) != jnp.result_type(old):
            raise ValueError(f"Task.on_update: table {name!r} must keep shape {np.shape(old)} and dtype "
                             f"{jnp.result_type(old)}")
    return ({**tables, **upd} if upd else tables), ({**task_log, **rec} if rec else task_log)


def actor_spec_for(env, cfg, family="enc_dec"):
    from ..nets.actor import ActorSpec
    a = cfg.learner.actor
    return ActorSpec(family, env.obs.hist_dim, env.obs.goal_dim, env.action_dim, tuple(a.hidden), a.latent,
                     env.obs.decoder_tail, a.out_scale, a.activation, a.precision, a.init, a.norm,
                     (a.input_norm and family == "mlp") or (a.input_ema > 0 and family == "enc_dec"),
                     cfg.learner.critic.norm_eps if family == "mlp" else 1e-5)


def actor_optimizer(OP, lr, eps=1e-8):
    """Global-norm and element-wise clipping, then Adam (b1, b2) or with muon_rms > 0 Muon on the actor's hidden
    matrices, then the muP step multipliers when mup_scale."""
    if OP.muon_rms > 0:
        base = muon(lr, OP.muon_rms, OP.b1, OP.b2, eps=eps)
    else:
        base = optax.adam(lr, b1=OP.b1, b2=OP.b2, eps=eps)
    parts = [optax.clip_by_global_norm(OP.global_clip)] if OP.global_clip > 0 else []
    if OP.elem_clip > 0:
        parts.append(optax.clip(OP.elem_clip))
    parts.append(base)
    if OP.mup_scale:
        parts.append(mup_scale(OP.mup_base, OP.muon_rms > 0, ("enc", "dec", "net")))
    return optax.chain(*parts)


class Trainer:
    def __init__(self, cfg, task, out, resume=None, log=print):
        """cfg: resolved Config; task: the Task instance (tasks.registry.get(cfg.task.family)(cfg.task))."""
        self.cfg, self.task, self.out, self.resume, self.log = cfg, task, Path(out), resume, log

    def run(self):  # noqa: C901 - one linear setup followed by the loop
        from ..nets import actor as actor_net, critic as critic_net
        from ..policy.spec import write_spec
        from ..samplers import reset as reset_mod
        cfg, out, log = self.cfg, self.out, self.log
        L = cfg.learner
        W, T, C, K = L.window, L.targets, L.critic, L.collector
        jax_setup()
        (out / "ckpt").mkdir(parents=True, exist_ok=True)
        assert len(jax.local_devices()) == 1, "one GPU per run (set CUDA_VISIBLE_DEVICES)"

        task = self.task
        n = L.num_envs
        use_collector = K.replay_steps > 0
        use_replay = use_collector and cfg.sampler.start == "uniform"  # windows start from the replay
        nc = K.envs or n
        built = task.build({"batch_sizes": (n, nc) if use_collector else (n,)})
        env = built.env
        rec = {"gpu": jax.devices()[0].device_kind, "task": built.record, "start": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "resume": str(self.resume) if self.resume else None,
               "budget": {"updates": cfg.run.updates, "hours": cfg.run.hours}}
        with open(out / "run.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        log(f"task {cfg.task.family}: {built.record.get('clips')} clips, {built.record.get('frames')} frames, "
            f"physics {built.record['physics'].get('backend')}; envs/update {n}; hist {env.obs.hist_dim} goal "
            f"{env.obs.goal_dim} critic {env.obs.critic_dim}")

        spec = actor_spec_for(env, cfg, task.actor_family)
        act_apply, act_encode, act_decode = actor_net.make(spec)
        crit_apply = critic_net.make(L.actor.precision, C.activation, C.norm)
        key = jax.random.PRNGKey(cfg.run.seed)
        key, ka, kc = jax.random.split(key, 3)
        actor = actor_net.init(ka, spec)
        critic = critic_net.init(kc, env.obs.critic_dim, C.hidden, C.init, C.norm, C.out_scale)
        key = jax.random.fold_in(key, 0)

        S, OP = L.schedule, L.optim
        opt_a = actor_optimizer(OP, policy_schedule(S, OP.lr, 1))
        opt_r = actor_optimizer(OP, policy_schedule(S, T.lr, T.steps), eps=T.eps)
        opt_c = adam(lr_schedule(S, OP.lr if C.lr < 0 else C.lr, C.epochs * C.minibatches, critic_floor(S)), C.b1, C.b2,
                     OP.global_clip if C.grad_clip < 0 else C.grad_clip, 0.0)
        if OP.mup_scale:
            opt_c = optax.chain(opt_c, mup_scale(OP.mup_base, False))
        st_a, st_c = opt_a.init(actor), opt_c.init(critic)
        cnorm = critic_mod.init_norm(env.obs.critic_dim)
        env_kind = built.space.kind == "env"  # the task resets itself: a pool of its reset states
        if env_kind:
            sampler, samp = None, {"none": jnp.zeros(())}
        else:
            sampler = reset_mod.make(built.space, cfg.sampler)
            samp = sampler.init()
        g_max = env.max_reward * (1 - L.gamma ** W.max_episode_steps) / (1 - L.gamma)
        tables = env.tables()
        declared = frozenset(tables)  # the task's tables: the only entries Task.on_update may replace

        def task_update(k, tables, outs, task_log):
            return task_update_step(task, declared, k, tables, outs, task_log)

        start_it, env_steps0, wall0, n_ema = 0, 0, 0.0, 0
        actor_ema = actor if L.ema.decay > 0 else None
        ck = None
        if self.resume:
            ck, meta = checkpoint.read(self.resume)
            actor = checkpoint.restore(ck, "actor", actor)
            critic = checkpoint.restore(ck, "critic", critic)
            cnorm = checkpoint.restore(ck, "cnorm", cnorm)
            st_a = checkpoint.restore(ck, "opt_actor", st_a)
            st_c = checkpoint.restore(ck, "opt_critic", st_c)
            samp = checkpoint.restore(ck, "sampler", samp)
            if actor_ema is not None:
                actor_ema = checkpoint.restore(ck, "actor_ema", actor)
            start_it, env_steps0, wall0 = int(meta["update"]), int(meta["env_steps"]), float(meta["wall_s"])
            n_ema = int(meta.get("n_ema", start_it))
            log(f"resumed from {self.resume} at update {start_it}")

        from . import aux as aux_mod  # auxiliary models (learner.aux): states in the tables as "aux/<name>"
        aux_models = [aux_mod.get(nm) for nm in L.aux]
        aux_st = {m.name: m.init(jax.random.fold_in(jax.random.PRNGKey(cfg.run.seed), 31 + i), env)
                  for i, m in enumerate(aux_models)}
        if aux_st and ck is not None and "aux" in checkpoint.names(ck):
            aux_st = checkpoint.restore(ck, "aux", aux_st)
        tables = {**tables, **{f"aux/{k}": v for k, v in aux_st.items()}}
        j_aux = {m.name: jax.jit(m.update) for m in aux_models}
        tables, task_log = task_update(start_it, tables, None, {})

        def sample_resets(k, probs, tables, size):
            """size reset states: from the reset sampler's distribution `probs`, or for tasks that reset themselves
            from the pool of reset states `probs` (shifted by a random offset)."""
            k1, k2 = jax.random.split(k)
            if env_kind:
                m = jax.tree_util.tree_leaves(probs)[0].shape[0]
                idx = (jnp.arange(size) + jax.random.randint(k1, (), 0, m)) % m
                return jax.tree_util.tree_map(lambda x: x[idx], probs)
            idx = jax.random.choice(k1, built.space.n, (size,), p=probs)
            return jax.vmap(env.bind(tables).reset)(jax.random.split(k2, size), idx)

        key, kr = jax.random.split(key)
        if env_kind:
            j_pool = jax.jit(lambda k, t: env.bind(t).batch_reset(k, n))
            probs0 = j_pool(jax.random.fold_in(kr, 5), tables)
        else:
            probs0 = jax.jit(sampler.probs)(samp)

        @jax.jit
        def probe(k, tables):
            k1, k2 = jax.random.split(k)
            s_r = sample_resets(k1, probs0, tables, 256)
            return (s_r, *env.bind(tables).select_probe(s_r, k2))

        skip = None
        if hasattr(env, "select_probe") and not env_kind:
            states = probe(jax.random.fold_in(kr, 21), tables)
            skip = skip_mask(*states)
            nskip = sum(jax.tree_util.tree_leaves(skip))
            log(f"state select: {nskip} of {len(jax.tree_util.tree_leaves(skip))} leaves skipped")
            del states

        remat_policy = built.remat_policy if W.remat else None
        WMODE = cfg.wm.mode
        wmodel = None
        if WMODE != "off":
            from .wm import WorldModel, make_imagined_window
            assert use_collector, "WM mode: needs the data collector (learner.collector.replay_steps > 0)"
            assert WMODE == "backward" or not T.enabled, "wm.mode both: a direct actor step (learner.targets off)"
            wmodel = WorldModel(env, cfg.wm, S, nc)
            wp, w_st, wbuf = wmodel.init(jax.random.fold_in(kr, 9), K.replay_steps)
            if ck is not None and "wm_net" in checkpoint.names(ck):
                wp = {"net": checkpoint.restore(ck, "wm_net", wp["net"]), "norm": checkpoint.restore(ck, "wm_norm", wp["norm"])}
                w_st = checkpoint.restore(ck, "wm_opt", w_st)
            j_wfit = jax.jit(wmodel.make_fit())
            n_w = sum(x.size for x in jax.tree_util.tree_leaves(wp["net"]))
            log(f"world model ({cfg.wm.arch}): {n_w / 1e6:.2f}M parameters, {cfg.wm.batches} x {cfg.wm.batch} windows "
                f"of {cfg.wm.window} steps per update, mode {WMODE}")
        else:
            wp = None
        window = make_window(env, W, L.gamma, (act_apply, act_encode, act_decode), crit_apply,
                             g_max=float(g_max) if C.value_bound else None,
                             record_pre=C.state == "pre" or C.norm_source == "pre", record_obs=T.enabled,
                             remat_policy=remat_policy, skip=skip, eps=C.norm_eps, wmodel=wmodel,
                             record_aux=bool(aux_models), record_sym=T.enabled and T.mirror_loss > 0)
        fit_critic = critic_mod.make_fit(C, L.gamma, crit_apply, opt_c)
        tgt_update = targets_mod.make_update(T, W.horizon, n, W.cot_clip, S.decay_steps, env.action_scale, act_apply,
                                             opt_r, S.decay_start,
                                             env.mirror() if T.mirror_loss > 0 else None,
                                             env.row_groups if W.group_stats else 1)

        def reset_states(k, probs):
            st = sample_resets(k, probs, tables, n)
            ages = jax.random.randint(jax.random.fold_in(k, 1), (n,), 0, W.max_episode_steps)
            return env.with_age(st, ages) if hasattr(env, "with_age") else st._replace(ep=ages.astype(st.ep.dtype))

        state = jax.jit(reset_states)(kr, probs0)
        if L.actor.input_ema > 0 and spec.family == "enc_dec" and not self.resume:  # statistics of the first batch
            assert not W.hoist_encoder, "learner.actor.input_ema: not with learner.window.hoist_encoder"
            h0, g0 = jax.jit(lambda s, k: batched(env, tables)["policy_obs"](s, jax.random.split(k, n)))(
                state, jax.random.fold_in(kr, 4))
            x0 = jnp.concatenate([h0, g0], -1)
            actor = {**actor, "obs_norm": (x0.mean(0), jnp.maximum(x0.var(0), 1e-6))}
        if use_collector:
            collect = collector.make_collect(env, K, W.max_episode_steps, act_apply, sample_resets, skip, wmodel)

            @jax.jit
            def init_collector(k, probs, tables):
                kc1, kc2 = jax.random.split(k)
                cs = sample_resets(kc1, probs, tables, nc)
                ages = jax.random.randint(kc2, (nc,), 0, W.max_episode_steps)
                cs = env.with_age(cs, ages) if hasattr(env, "with_age") else cs._replace(ep=ages.astype(cs.ep.dtype))
                return (cs, *collector.init_replay(env, cs, K.replay_steps))

            cstate, pool, ptr = init_collector(jax.random.fold_in(kr, 3), probs0, tables)
            gib = sum(x.nbytes for x in jax.tree_util.tree_leaves(pool)) / 2 ** 30
            log(f"replay: {K.replay_steps * nc} states ({gib:.1f} GiB), collector {nc} envs, {1 / K.utd:.2f} "
                f"steps/update, noise {K.noise}")
        else:
            pool, ptr = jnp.zeros((1,)), jnp.zeros((2,), jnp.int32)
        if T.enabled:
            st_r = opt_r.init(actor)
            if ck is not None:
                st_r = checkpoint.restore(ck, "opt_targets", st_r)
            buf = targets_mod.init_buffer(T, W.horizon, n, env.obs.hist_dim, env.obs.goal_dim, env.action_dim, st_r,
                                          start_it)
            log(f"action-target buffer: {T.windows} windows x {W.horizon} x {n} "
                f"({sum(x.nbytes for x in jax.tree_util.tree_leaves(buf)) / 2**30:.1f} GiB)")
        else:
            buf = {"count": jnp.int32(0)}
        del ck

        def actor_step(actor, st_a, critic, cnorm, state, pool, ptr, probs, key, tables, buf, wp_=None):
            k1, k2 = jax.random.split(key)
            k3 = jax.random.fold_in(key, 1)
            reset_state = jax.lax.stop_gradient(sample_resets(k1, probs, tables, n))
            if use_replay:
                start = collector.draw_starts(env, pool, ptr, n, k3, tables)
            else:
                start = state
            stats = {}
            if T.enabled:
                (loss, (state, outs)), (gd, g_probe) = jax.value_and_grad(window, argnums=(8, 7), has_aux=True)(
                    actor, critic, cnorm, start, reset_state, k2, tables, jnp.zeros(2),
                    jnp.zeros((W.horizon, n, env.action_dim)), wp_)
                clip_stats = g_probe / W.horizon
            elif W.cot_clip > 0:
                (loss, (state, outs)), (g, g_probe) = jax.value_and_grad(window, argnums=(0, 7), has_aux=True)(
                    actor, critic, cnorm, start, reset_state, k2, tables, jnp.zeros(2), None, wp_)
                clip_stats = g_probe / W.horizon
            else:
                (loss, (state, outs)), g = jax.value_and_grad(window, has_aux=True)(
                    actor, critic, cnorm, start, reset_state, k2, tables, None, None, wp_)
                clip_stats = jnp.zeros(2)
            f = batched(env, tables)
            hist, goal = f["policy_obs"](state, jax.random.split(k1, n))
            a_old = act_apply(actor, hist, goal)
            if T.enabled:
                actor, buf, gnorm, at_stats = tgt_update(actor, buf, gd, outs, jax.random.fold_in(key, 2))
                clip_stats = jnp.concatenate([clip_stats, at_stats])
            else:
                gnorm = optax.global_norm(g)
                finite = jnp.isfinite(gnorm)
                if OP.halt_grad_norm > 0:
                    finite = finite & (gnorm <= OP.halt_grad_norm)
                g = jax.tree_util.tree_map(lambda x: jnp.where(finite, x, 0.0), g)
                upd, st_new = opt_a.update(g, st_a, actor)
                actor_new = optax.apply_updates(actor, upd)
                actor = jax.tree_util.tree_map(lambda a, b: jnp.where(finite, a, b), actor_new, actor)
                st_a = jax.tree_util.tree_map(lambda a, b: jnp.where(finite, a, b), st_new, st_a)
            da = (act_apply(actor, hist, goal) - a_old) * env.action_scale
            if L.actor.input_ema > 0 and spec.family == "enc_dec":  # EMA of the input statistics at the current states
                x, r_ = jnp.concatenate([hist, goal], -1), L.actor.input_ema
                mean, sq = x.mean(0), (x ** 2).mean(0)
                m0, v0 = actor["obs_norm"]
                actor = {**actor, "obs_norm": ((1 - r_) * m0 + r_ * mean,
                                               (1 - r_) * v0 + r_ * jnp.maximum(sq - mean ** 2, 1e-6))}
            stats["dq_rms"] = jnp.sqrt(jnp.mean(da ** 2))
            stats["dq_env_q"] = jnp.quantile(jnp.sqrt(jnp.mean(da ** 2, -1)), jnp.array([0.5, 0.95, 1.0]))
            stats["clip_stats"] = clip_stats
            for k in ("hist", "goal", "a_pi", "symw", "group"):
                outs.pop(k, None)
            return actor, st_a, state, outs, loss, gnorm, buf, stats

        if WMODE == "both":
            img_objective = make_imagined_window(env, W, cfg.wm, L.gamma, act_apply, crit_apply, wmodel, C.norm_eps)

            def actor_step_img(actor, st_a, critic, cnorm, pool, ptr, key, tables, wp_):
                """both: a direct actor step on the imagined window from replay starts."""
                k1, k2 = jax.random.split(key)
                s0 = collector.draw_starts(env, pool, ptr, n, k1, tables)
                (loss, (outs, survH)), (g, g_probe) = jax.value_and_grad(img_objective, argnums=(0, 7), has_aux=True)(
                    actor, critic, cnorm, s0, k2, wp_, tables, jnp.zeros(2))
                gnorm = optax.global_norm(g)
                fin = jnp.isfinite(gnorm)
                g = jax.tree_util.tree_map(lambda x: jnp.where(fin, x, 0.0), g)
                upd, st_new = opt_a.update(g, st_a, actor)
                actor_new = optax.apply_updates(actor, upd)
                ok = fin & jnp.all(jnp.array([jnp.all(jnp.isfinite(x)) for x in jax.tree_util.tree_leaves(actor_new)]))
                actor = jax.tree_util.tree_map(lambda a, b: jnp.where(ok, a, b), actor_new, actor)
                st_a = jax.tree_util.tree_map(lambda a, b: jnp.where(ok, a, b), st_new, st_a)
                outs = {**outs, "term": outs.pop("dsoft"), "done": jnp.zeros(outs["r"].shape, bool)}
                outs.pop("a_pi")
                stats = {"dq_rms": jnp.zeros(()), "dq_env_q": jnp.zeros(3), "clip_stats": g_probe / W.horizon,
                         "surv_end": jnp.mean(survH), "skip_actor": 1.0 - ok.astype(jnp.float32)}
                return actor, st_a, outs, loss, gnorm, stats

        def critic_step(critic, st_c, cnorm, outs, key):
            return fit_critic(critic, st_c, cnorm, outs, key)

        def stats_step(cnorm, samp, outs, tgt):
            xs = outs["cobs_pre" if C.norm_source == "pre" else "cobs"]
            cnorm = critic_mod.update_norm(cnorm, xs.reshape(-1, xs.shape[-1]), C.norm_rate, C.norm_kind)
            if sampler is not None and "index" in outs:
                samp = sampler.update(samp, outs["index"], tgt / g_max)
            return cnorm, samp

        j_actor = jax.jit(actor_step, donate_argnums=(10,))
        j_critic = jax.jit(critic_step)
        j_stats = jax.jit(stats_step)
        j_probs = jax.jit(sampler.probs) if sampler is not None else None
        j_ema = jax.jit(ema_update)
        probs = j_probs(samp) if sampler is not None else probs0
        t0 = time.time()
        j_actor_exact = None
        if WMODE == "both":
            j_img = jax.jit(actor_step_img).lower(actor, st_a, critic, cnorm, pool, ptr, key, tables, wp).compile()
        else:
            if WMODE == "backward":
                j_actor_exact = j_actor.lower(actor, st_a, critic, cnorm, state, pool, ptr, probs, key, tables,
                                              buf).compile() if cfg.wm.use_after > 0 else None
                j_actor = jax.jit(actor_step, donate_argnums=(10,)).lower(
                    actor, st_a, critic, cnorm, state, pool, ptr, probs, key, tables, buf, wp).compile()
            else:
                j_actor = j_actor.lower(actor, st_a, critic, cnorm, state, pool, ptr, probs, key, tables, buf).compile()
        if use_collector:
            if wmodel is not None:
                j_collect = jax.jit(collect, donate_argnums=(2, 3)).lower(actor, cstate, pool, ptr, probs, key, tables,
                                                                         wp, wbuf, jnp.int32(0)).compile()
            else:
                j_collect = jax.jit(collect, donate_argnums=(2, 3)).lower(actor, cstate, pool, ptr, probs, key,
                                                                         tables).compile()
        log(f"compiled the update in {time.time() - t0:.0f} s")

        evs = []  # [(protocol name, evaluator, result file, results)]
        E = cfg.eval
        if E.protocol and E.every > 0:
            from ..eval.runner import load_protocol
            for name in (E.protocol, *E.extra_protocols):
                proto = load_protocol(name)
                ev = task.evaluator(proto, {"actor_spec": spec})
                f_ = out / f"eval_{proto['name']}.json"
                res_ = json.loads(f_.read_text()) if f_.exists() else {"run": out.name, "results": {}}
                res_["protocol"], res_["clips"] = proto, ev.names
                evs.append((proto["name"], ev, f_, res_))
            log(f"evaluation inside training: {[e[0] for e in evs]} every {E.every} updates "
                f"(every {E.dense_every} before {E.dense_until})")

        def eval_due(it):
            if not evs or it == 0:
                return False
            return it % E.every == 0 or (it < E.dense_until and it % E.dense_every == 0)

        def run_eval(it, wall_s):
            t = time.time()
            a = actor_ema if (actor_ema is not None and E.actor == "ema") else actor
            for name, ev, f_, res_ in evs:
                if str(it) in res_["results"]:
                    continue
                t1 = time.time()
                rec = ev.evaluate(a)
                rec.update(update=it, wall_s=wall_s, actor="ema" if a is actor_ema else "live",
                           seconds=round(time.time() - t1, 1))
                res_["results"][str(it)] = rec
                f_.write_text(json.dumps(res_))
                log(json.dumps({"eval": it, "protocol": name,
                                **{k: rec[k] for k in ("full_norm_return", "failed_clips", "return", "lin_err", "yaw_err",
                                                    "falls", "seconds")
                                   if k in rec}}))
            return time.time() - t

        probes = None
        if cfg.sampler.probe_share > 0:
            from ..samplers.probes import EvalGuidedResets
            from .probe import make_probe
            probes = EvalGuidedResets(built.space, cfg.sampler, n, cfg.run.seed)
            probe_run = make_probe(task.eval_env(env), probes.steps, act_apply)
            log(f"evaluation-guided resets: {len(probes.tiles)} tiles, {n} probes of {probes.steps} steps every "
                f"{cfg.sampler.probe_every} updates from update {cfg.sampler.probe_start}, share "
                f"{cfg.sampler.probe_share}")

        spec_written = False

        def save_light(it, wall_s, env_steps):
            nonlocal spec_written
            which = "ema" if actor_ema is not None else "live"
            a = actor_ema if actor_ema is not None else actor
            checkpoint.save(out / "ckpt" / f"actor_{it:06d}.npz", {"actor": a},
                            {"update": it, "wall_s": wall_s, "env_steps": env_steps, "actor": which})
            if not spec_written:
                write_spec(out / "policy_spec.json", task, env, spec)
                spec_written = True

        def save_full(it, wall_s, env_steps):
            trees = {"actor": actor, "critic": critic, "cnorm": cnorm, "opt_actor": st_a, "opt_critic": st_c,
                     "sampler": samp}
            if actor_ema is not None:
                trees["actor_ema"] = actor_ema
            if T.enabled:
                trees["opt_targets"] = buf["opt"]
            if wmodel is not None:
                trees.update(wm_net=wp["net"], wm_norm=wp["norm"], wm_opt=w_st)
            if aux_st:
                trees["aux"] = aux_st
            path = out / "ckpt" / f"full_{it:06d}.npz"
            checkpoint.save(path, trees, {"update": it, "wall_s": wall_s, "env_steps": env_steps, "n_ema": n_ema})
            for old in (out / "ckpt").glob("full_*.npz"):
                if old != path:
                    old.unlink()

        logf = open(out / "log.jsonl", "a")
        t_start, env_steps = time.time() - wall0, env_steps0
        col_acc, col_terms, hist_rows = 0.0, [], []
        hist_probe, probes_focus = [], None
        w_ptr, w_filled = 0, 0
        budget_s = 3600 * cfg.run.hours if cfg.run.hours > 0 else None
        it = start_it
        for it in range(start_it, cfg.run.updates + 1):
            out_of_time = budget_s is not None and time.time() - t_start >= budget_s
            last = it == cfg.run.updates or out_of_time
            if it % cfg.run.ckpt_every == 0 or last:
                save_light(it, time.time() - t_start, env_steps)
            if (it % cfg.run.full_ckpt_every == 0 and it > start_it) or last:
                save_full(it, time.time() - t_start, env_steps)
            if eval_due(it) or (last and evs):
                t_start += run_eval(it, time.time() - t_start)  # evaluation time is not training time
            if last:
                break
            key, k1, k2 = jax.random.split(key, 3)
            t1 = time.time()
            if use_collector:
                col_acc += 1.0 / K.utd
                n_col = int(col_acc) + (max(cfg.wm.collect_warmup, cfg.wm.window + 1) if (wmodel is not None
                                                                                         and it == start_it) else 0)
                for j in range(n_col):
                    kc = jax.random.fold_in(k1, 100 + j)
                    if wmodel is not None:
                        cstate, pool, ptr, ct, wp, wbuf = j_collect(actor, cstate, pool, ptr, probs, kc, tables, wp,
                                                                    wbuf, jnp.int32(w_ptr))
                        w_ptr = (w_ptr + 1) % K.replay_steps
                        w_filled = min(w_filled + 1, K.replay_steps)
                    else:
                        cstate, pool, ptr, ct = j_collect(actor, cstate, pool, ptr, probs, kc, tables)
                    col_terms.append(ct)
                col_acc -= int(col_acc)
            wm_rec = {}
            if wmodel is not None and it >= cfg.wm.start:
                wp, w_st, wl, wnse = j_wfit(wp, w_st, wbuf, jnp.int32(w_ptr), jnp.int32(w_filled),
                                            jax.random.fold_in(k2, 23))
                wm_rec = {"wm_loss": wl, "wm_err": wnse}
            wm_on = wmodel is not None and it >= cfg.wm.use_after
            if WMODE == "both":
                if not wm_on:
                    tables, task_log = task_update(it + 1, tables, None, task_log)
                    continue
                actor, st_a, outs, loss, gnorm, stats = j_img(actor, st_a, critic, cnorm, pool, ptr, k1, tables, wp)
            elif WMODE == "backward" and wm_on:
                actor, st_a, state, outs, loss, gnorm, buf, stats = j_actor(actor, st_a, critic, cnorm, state, pool,
                                                                           ptr, probs, k1, tables, buf, wp)
            else:
                ja = j_actor_exact if j_actor_exact is not None else j_actor
                actor, st_a, state, outs, loss, gnorm, buf, stats = ja(actor, st_a, critic, cnorm, state, pool, ptr,
                                                                      probs, k1, tables, buf)
            if OP.halt_grad_norm > 0 and not T.enabled:
                gn = float(gnorm)
                if not (np.isfinite(gn) and gn <= OP.halt_grad_norm):  # this update was not applied
                    log(f"actor gradient norm {gn} at update {it} above learner.optim.halt_grad_norm: stopping")
                    (out / "HALTED").write_text(json.dumps({"update": it, "grad_norm": gn, "env_steps": env_steps}))
                    return it
            if actor_ema is not None:
                actor_ema = j_ema(actor_ema, actor, jnp.float32(ema_mod.decay_at(L.ema, n_ema)))
                n_ema += 1
            hist_rows.append(stats)
            for i, nm in enumerate(aux_st):  # the auxiliary models' updates on this update's window records
                aux_st[nm] = j_aux[nm](aux_st[nm], outs, jax.random.fold_in(k2, 41 + i))
                tables = {**tables, f"aux/{nm}": aux_st[nm]}
            critic, st_c, closs, tgt, cfit = j_critic(critic, st_c, cnorm, outs, k2)
            cnorm, samp = j_stats(cnorm, samp, outs, tgt)
            if sampler is not None:
                probs = j_probs(samp)
            elif (it + 1) % cfg.sampler.env_reset_every == 0:  # a fresh pool of the task's reset states
                probs = j_pool(jax.random.fold_in(k2, 11), tables)
            tables, task_log = task_update(it + 1, tables, outs, task_log)  # the tables of the next update
            if "obs_norm" in actor and spec.family == "mlp":  # the mlp actor reads the critic normaliser's statistics
                actor = {**actor, "obs_norm": (cnorm[0], cnorm[1])}
                if actor_ema is not None:
                    actor_ema = {**actor_ema, "obs_norm": (cnorm[0], cnorm[1])}
            if probes is not None:
                if probes.due(it):
                    pol = actor_ema if actor_ema is not None else actor
                    prec = probes.sweep(lambda f0: jax.device_get(probe_run(pol, jnp.asarray(f0), tables)))
                    hist_probe.append({"update": it, **prec})
                if probes.focus is not None:
                    sh = cfg.sampler.probe_share
                    probes_focus = probes_focus if probes_focus is not None and probes_focus[0] is probes.focus \
                        else (probes.focus, jnp.asarray(probes.focus))
                    probs = (1.0 - sh) * probs + sh * probes_focus[1]
            jax.block_until_ready(critic)
            env_steps += n * W.horizon
            if it % cfg.run.log_every == 0:
                h = jax.device_get(hist_rows)
                o = jax.device_get({k: outs[k] for k in ("r", "term", "terms") if k in outs})
                mr = env.max_reward or 1.0
                r = {"update": it, "wall_s": time.time() - t_start, "update_s": time.time() - t1,
                     "env_steps": env_steps, "actor_loss": float(loss), "grad_norm": float(gnorm),
                     "dq_rms": [round(float(x["dq_rms"]), 5) for x in h],
                     "dq_env_q": [[round(float(v), 5) for v in x["dq_env_q"]] for x in h],
                     "clip_stats": [[round(float(v), 4) for v in x["clip_stats"]] for x in h],
                     "critic_loss": float(closs), "critic_fit": [round(float(x), 5) for x in cfit],
                     "rew_mean": float(o["r"].mean() / mr), "term_rate": float(o["term"].mean()),
                     **{f"rew/{k}": float(v.mean() / mr) for k, v in o.get("terms", {}).items()}}
                if wm_rec:
                    r["wm_loss"] = float(wm_rec["wm_loss"])
                    r["wm_err"] = [round(float(x), 5) for x in wm_rec["wm_err"]]
                if task_log:
                    r["task"] = task_log
                    task_log = {}
                if hist_probe:
                    r["probes"] = hist_probe
                    hist_probe = []
                if use_collector:
                    r["collector_term_rate"] = float(np.mean([float(c) for c in col_terms])) if col_terms else None
                    r["replay_fill"] = int(ptr[1])
                if built.diagnostics is not None:
                    r["physics_diag"] = built.diagnostics()
                if it % 100 == 0 or it in (10, 30):
                    ms = jax.local_devices()[0].memory_stats() or {}
                    r["gpu_mem_gb"] = {k: round(v / 1e9, 2) for k, v in ms.items()
                                       if k in ("bytes_in_use", "peak_bytes_in_use", "bytes_limit")}
                logf.write(json.dumps(r) + "\n")
                logf.flush()
                log(json.dumps({k: r[k] for k in ("update", "wall_s", "update_s", "actor_loss", "critic_loss",
                                                  "rew_mean", "term_rate")}))
                if not (np.isfinite(r["actor_loss"]) and np.isfinite(r["critic_loss"])):
                    log(f"non-finite loss at update {it}: stopping, run diverged")
                    (out / "DIVERGED").write_text(str(it))
                    return it
                hist_rows, col_terms = [], []
        (out / "DONE").write_text(str(it))
        return it
