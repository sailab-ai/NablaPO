"""The WM mode in the learner: a world model fit online on the collector's transitions, used in the BPTT windows.

  backward: windows through the simulator; each step's derivatives are the world model's (the forward values stay the
            simulator's: s' = sg(s'_sim) + s'_wm - sg(s'_wm) on the model state).
  both:     windows from replay states through the world model alone (no resets, terminations replaced by the task's
            smooth survival), a direct actor step on the window objective, the critic on TD(lambda) targets with the
            soft termination 1 - survival.
  aux:      the model is fit (every wm.every updates) but the windows run on the simulator with exact derivatives; it
            plays the pre-exams and the deployment stream (core.wm_play).

The task supplies (all on whole batches): the model state (TaskEnv.wm_layout, wm_vec), the successor of a state from a
model state and the action (wm_next), a stepped state with its model state replaced (wm_replace), the model's action
input (wm_action), an optional context vector (wm_ctx, wm_ctx_dim), the smooth survival (survival) and, for mirror
augmentation, the left-right joint maps (wm_mirror) and the context mirror (wm_mirror_ctx).
"""

import jax
import jax.numpy as jnp
import optax

from ..wm import models
from .critic import normalize as _normalize
from .schedules import lr_schedule
from .windows import batched, clip_rows_to_median


def wm_dims(net):
    """Muon dimension numbers for a world-model MLP (a list of layer dicts): the hidden matrices."""
    return [{k: optax.contrib.MuonDimensionNumbers(0, 1) if k == "w" and 0 < i < len(net) - 1 else None for k in p}
            for i, p in enumerate(net)]


class WorldModel:
    """The task's world model with its optimizer and replay of transitions."""

    def __init__(self, env, cfg, sched_cfg, nc):
        mjm, naux, dt = env.wm_layout()
        self.env = env
        self.L = models.Layout(mjm, naux, dt)
        self.ctx_dim = int(getattr(env, "wm_ctx_dim", 0))
        self.model = models.WM(self.L, cfg.arch, env.action_dim, self.ctx_dim, cfg.precision, cfg.unroll)
        self.cfg, self.nc = cfg, nc
        lr = cfg.lr if cfg.lr_const else lr_schedule(sched_cfg, cfg.lr, cfg.batches)
        if cfg.optimizer == "muon":
            base = optax.contrib.muon(lr, adam_learning_rate=lr, beta=0.95, adam_b1=0.9, adam_b2=0.999,
                                      consistent_rms=cfg.muon_rms, muon_weight_dimension_numbers=wm_dims)
        else:
            base = optax.adam(lr, b1=0.9, b2=0.999)
        self.opt = optax.chain(optax.clip_by_global_norm(1.0), base)

    def init(self, key, rows):
        """(params, optimizer state, replay) with a replay of `rows` collector steps."""
        wp = self.model.init(key, tuple(self.cfg.hidden))
        L, nc, ns, nu = rows, self.nc, self.L.ns, self.model.nu
        buf = {"s0": jnp.zeros((L, nc, ns)), "a": jnp.zeros((L, nc, nu)), "s1": jnp.zeros((L, nc, ns)),
               "done": jnp.ones((L, nc), bool), "ok": jnp.zeros((L, nc), bool),
               "ctx": jnp.zeros((L, nc, self.ctx_dim))}
        return wp, self.opt.init(wp["net"]), buf

    def record(self, wp, buf, ptr, s0, a, s1, done, ok, ctx):
        """Write one collector step into the replay row ptr and merge it into the running normalisers."""
        s1 = jnp.where(ok[:, None], s1, 0.0)
        buf = {"s0": buf["s0"].at[ptr].set(s0), "a": buf["a"].at[ptr].set(a), "s1": buf["s1"].at[ptr].set(s1),
               "done": buf["done"].at[ptr].set(done), "ok": buf["ok"].at[ptr].set(ok),
               "ctx": buf["ctx"].at[ptr].set(ctx)}
        norm = self.model.update_norms(wp["norm"], s0, s1, a, ok.astype(jnp.float32),
                                       ctx if self.ctx_dim else None)
        return {"net": wp["net"], "norm": norm}, buf

    def make_fit(self):
        """fit(wp, opt_state, buf, ptr, filled, key) -> (wp, opt_state, mean window loss, per-step error of the last
        batch): cfg.batches optimizer steps on cfg.batch windows of cfg.window transitions from the filled replay; a
        window is cut after an episode end (the ending transition still counts) and at non-finite successors."""
        cfg, nc, W = self.cfg, self.nc, self.cfg.window
        model, opt, cd = self.model, self.opt, self.ctx_dim
        m_mir = int(cfg.batch * cfg.mirror)
        if m_mir:
            perm, sign = (jnp.asarray(x) for x in self.env.wm_mirror())
            mctx = self.env.wm_mirror_ctx

        def fit(wp, st, buf, ptr, filled, key):
            L = buf["a"].shape[0]
            norm = wp["norm"]

            def one(c, k):
                net, st = c
                ke, kt = jax.random.split(k)
                e = jax.random.randint(ke, (cfg.batch,), 0, nc)
                i0 = jax.random.randint(kt, (cfg.batch,), 0, jnp.maximum(filled - W + 1, 1))
                idx = (ptr - filled + i0[None] + jnp.arange(W)[:, None]) % L
                s0 = buf["s0"][idx[0], e]
                s1, acts = buf["s1"][idx, e[None]], buf["a"][idx, e[None]]
                dn, ok = buf["done"][idx, e[None]], buf["ok"][idx, e[None]]
                ctx = buf["ctx"][idx[0], e] if cd else None
                before = jnp.concatenate([jnp.ones((1, cfg.batch)), jnp.cumprod(1.0 - dn[:-1].astype(jnp.float32), 0)])
                mask = before * ok.astype(jnp.float32)
                if m_mir:  # the first m_mir windows replaced by their left-right mirror images
                    mi = lambda x, y: jnp.concatenate([y, x[..., m_mir:, :]], -2)  # noqa: E731
                    s0 = mi(s0, model.mirror_state(s0[:m_mir], perm, sign))
                    s1 = mi(s1, model.mirror_state(s1[:, :m_mir], perm, sign))
                    acts = mi(acts, acts[:, :m_mir][..., perm] * sign)
                    if cd:
                        ctx = mi(ctx, mctx(ctx[:m_mir]))
                (loss, nse), g = jax.value_and_grad(model.window_loss, has_aux=True)(net, norm, s0, s1, acts, mask, ctx)
                u, st = opt.update(g, st, net)
                return (optax.apply_updates(net, u), st), (loss, nse)

            (net, st), (ls, nses) = jax.lax.scan(one, (wp["net"], st), jax.random.split(key, cfg.batches))
            return {"net": net, "norm": norm}, st, ls.mean() / (W if cfg.arch == "it" else 1), nses[-1]
        return fit

    def apply(self, e, wp, state, action):
        """The model's next task state from `state` under `action` (the TaskEnv e's units)."""
        ctx = e.wm_ctx(state) if self.ctx_dim else None
        x = self.model.step(wp, e.wm_vec(state), e.wm_action(state, action), ctx)
        return e.wm_next(state, x, action)

    def mixed_step(self, e, wp, state, action, s2_sim):
        """backward mode: the simulator's next state with the model's derivatives."""
        sg = jax.lax.stop_gradient
        x_sim = e.wm_vec(s2_sim)
        ctx = e.wm_ctx(state) if self.ctx_dim else None
        x_wm = self.model.step(wp, e.wm_vec(state), e.wm_action(state, action), ctx)
        return e.wm_replace(s2_sim, sg(x_sim) + x_wm - sg(x_wm))


def make_imagined_window(env, wcfg, wm_cfg, gamma, act_apply, critic_apply, wmodel, eps=1e-5):
    """both mode: objective(actor, critic, cnorm, s0, key, wp, tables, probe) -> (-J, (outs, survival at the end)), J the
    mean over envs of sum_t gamma^t c_t r_t + gamma^H c_H V(s_H), c_{t+1} = c_t survival(s_{t+1}); action noise
    wm.act_noise; the per-sample action-cotangent clip learner.window.cot_clip in the backward."""
    H = wcfg.horizon
    norm = lambda n_, x: _normalize(n_, x, eps)  # noqa: E731

    def objective(actor, critic, cnorm, s0, key, wp, tables, probe):
        f = batched(env, tables)
        e = f["env"]
        keys = jax.random.split(key, H)
        nb = jax.tree_util.tree_leaves(s0)[0].shape[0]

        def body(c, k):
            s, acc, gam, surv = c
            hist, goal = f["policy_obs"](s, jax.random.split(k, nb))
            a_pi = act_apply(actor, hist, goal)
            a = a_pi + wm_cfg.act_noise * jax.random.normal(jax.random.fold_in(k, 7), a_pi.shape)
            if wcfg.cot_clip > 0:
                a = clip_rows_to_median(a, wcfg.cot_clip, probe)
            s2 = jax.checkpoint(lambda wp_, s_, a_: wmodel.apply(e, wp_, s_, a_))(wp, s, a)
            r, _ = f["reward"](s, s2, a)
            r = jnp.where(jnp.isfinite(r), r, 0.0)
            sv = e.survival(s2, tuple(wm_cfg.survival_tau))
            sv = jnp.where(jnp.isfinite(sv), sv, 0.0)
            cob, cob2 = f["critic_obs"](s), f["critic_obs"](s2)
            v2 = critic_apply(critic, norm(cnorm, jnp.where(jnp.isfinite(cob2), cob2, 0.0)))
            v2 = jnp.where(jnp.isfinite(v2), v2, 0.0)
            acc = acc + gam * surv * r
            surv = surv * sv
            gam = gam * gamma
            sg = jax.lax.stop_gradient
            out = {"cobs_pre": sg(cob), "cobs": sg(cob2), "r": sg(r), "v2": sg(v2), "dsoft": sg(1.0 - sv),
                   "a_pi": sg(a_pi)}
            return (s2, acc, gam, surv), out

        step = jax.checkpoint(body) if wcfg.remat else body
        (sH, acc, gam, surv), outs = jax.lax.scan(step, (s0, jnp.zeros(nb), jnp.ones(nb), jnp.ones(nb)), keys)
        cH = f["critic_obs"](sH)
        vH = critic_apply(critic, norm(cnorm, jnp.where(jnp.isfinite(cH), cH, 0.0)))
        tot = acc + gam * surv * jnp.where(jnp.isfinite(vH), vH, 0.0)
        return -jnp.mean(tot), (outs, surv)
    return objective
