"""Data collector and replay: collector envs run the current policy with action noise and the reset sampler, and
write their states (TaskEnv.compact rows) into a FIFO replay; windows start from states drawn from the filled part."""

import jax
import jax.numpy as jnp

from .tree import select
from .windows import batched


def init_replay(env, cstate, rows):
    """A replay of `rows` copies of the collector states, with only those counted as filled.
    Returns (pool, ptr) with ptr = [write position, number of filled entries]."""
    nc = cstate.index.shape[0]
    psize = rows * nc
    pool = jax.tree_util.tree_map(lambda x: jnp.tile(x, (rows,) + (1,) * (x.ndim - 1)), env.compact(cstate))
    return pool, jnp.array([nc % psize, nc], jnp.int32)


def make_collect(env, cfg, max_ep, actor_apply, sample_resets, skip=None, wmodel=None):
    """collect(actor, cstate, pool, ptr, probs, key, tables[, wp, wbuf, wptr]) -> (cstate, pool, ptr, termination
    rate[, wp, wbuf]); with a world model (wmodel) the transition (model state before, model action, true successor
    before any reset, episode end, finite) also goes into its replay row wptr and its normalisers."""

    def collect(actor, cstate, pool, ptr, probs, key, tables, wp=None, wbuf=None, wptr=None):
        f = batched(env, tables)
        nc = cstate.index.shape[0]
        k1, k2, k3 = jax.random.split(key, 3)
        hist, goal = f["policy_obs"](cstate, jax.random.split(k1, nc))
        a = actor_apply(actor, hist, goal)
        a = a + cfg.noise * jax.random.normal(k2, a.shape)
        s2 = f["step"](cstate, a)
        term = f["terminated"](s2)
        if wmodel is not None:
            e = f["env"]
            x0, x1 = e.wm_vec(cstate), e.wm_vec(s2)
            ok = jnp.all(jnp.isfinite(x1), -1)
            dn = term | f["truncated"](s2) | (s2.ep >= max_ep)
            ctx = e.wm_ctx(cstate) if wmodel.ctx_dim else jnp.zeros((nc, 0))
            wp, wbuf = wmodel.record(wp, wbuf, wptr, x0, e.wm_action(cstate, a), x1, dn, ok, ctx)
        done = term | f["truncated"](s2) | (s2.ep >= max_ep)
        s_next = select(done, sample_resets(k3, probs, tables, nc), s2, skip)
        psize = pool["index"].shape[0]
        pos = (ptr[0] + jnp.arange(nc)) % psize
        pool = jax.tree_util.tree_map(lambda p, v: p.at[pos].set(v), pool, env.compact(s_next))
        ptr = jnp.stack([(ptr[0] + nc) % psize, jnp.minimum(ptr[1] + nc, psize)])
        if wmodel is not None:
            return s_next, pool, ptr, jnp.mean(term), wp, wbuf
        return s_next, pool, ptr, jnp.mean(term)

    return collect


def draw_starts(env, pool, ptr, n, key, tables):
    """n start states drawn uniformly from the filled replay, with fresh RNG keys (a state drawn twice does not replay
    the same sensor noise)."""
    k1, k2 = jax.random.split(key)
    pick = jax.random.randint(k1, (n,), 0, ptr[1])
    e = env.bind(tables)
    rows = jax.tree_util.tree_map(lambda x: x[pick], pool)
    start = e.restore(rows) if getattr(e, "batched", False) else jax.vmap(e.restore)(rows)
    if hasattr(start, "key"):
        start = start._replace(key=jax.random.split(jax.random.fold_in(k2, 1), n))
    return start
