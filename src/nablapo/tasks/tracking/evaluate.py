"""Tracking evaluation: every clip of the library once from its first frame with the deterministic actor, in the
evaluation env (no DR, no noise) on the protocol's physics.

Per evaluation: full_norm_return (the reward summed over each whole clip, a fall forfeiting the rest, divided by its
maximum, averaged over clips), alive_frac, failed_frac, return_per_alive_step, fall causes (height / tilt test),
every reward term per alive step and per 10 s of clip time, joint errors and per-clip values.
"""

import jax
import jax.numpy as jnp
import numpy as np

from ...core.windows import batched
from .env import DT, TRACK_TERMS, CompactTrackingEnv, gravity_b

BIN = 500  # steps per time bin (10 s)
TERMS = (*TRACK_TERMS, "action_rate", "joint_limit")


def _step_fn(f, e, actor, act_apply, n):
    """The scan body of an evaluation rollout: one step of every env, its reward terms and fall bookkeeping."""
    def body(c, xs):
        t, k = xs
        state, alive, fall_t, cause, tsum, tbin, cbin, jerr, jabs = c
        hist, goal = f["policy_obs"](state, jax.random.split(k, n))
        a = act_apply(actor, hist, goal)
        s2 = f["step"](state, a)
        _, terms = f["reward"](state, s2, a)
        tv = jnp.stack([terms[nm] for nm in TERMS], -1)
        rq = e.ref_qpos[s2.index]
        q = s2.dx.qpos
        dz = jnp.abs(q[:, 2] - rq[:, 2])
        dg = jnp.abs(jax.vmap(gravity_b)(q[:, 3:7])[:, 2] - jax.vmap(gravity_b)(rq[:, 3:7])[:, 2])
        term = f["terminated"](s2)
        am = alive[:, None]
        tsum = tsum + jnp.where(am, tv, 0.0)
        b = t // BIN
        tbin = tbin.at[:, b].add(jnp.where(am, tv, 0.0))
        cbin = cbin.at[:, b].add(alive)
        dj = q[:, 7:] - rq[:, 7:]
        jerr = jerr + jnp.where(am, dj, 0.0)
        jabs = jabs + jnp.where(am, jnp.abs(dj), 0.0)
        newfall = alive & term
        fall_t = jnp.where(newfall, t + 1, fall_t)
        cause = jnp.where(newfall, (dz > e.cfg.term_height) * 1 + (dg > e.cfg.term_tilt) * 2, cause)
        alive = alive & ~term & ~f["truncated"](s2)
        return (s2, alive, fall_t, cause, tsum, tbin, cbin, jerr, jabs), None
    return body


def make_rollout(env, steps, act_apply):
    nb = steps // BIN + 1

    @jax.jit
    def run(actor, frames, key, tables):
        f = batched(env, tables)
        e = f["env"]
        n = frames.shape[0]
        k0, k1 = jax.random.split(key)
        state = f["reset"](jax.random.split(k0, n), frames)
        body = _step_fn(f, e, actor, act_apply, n)

        z = jnp.zeros
        init = (state, jnp.ones(n, bool), jnp.full(n, -1), jnp.zeros(n, jnp.int32), z((n, len(TERMS))),
                z((n, nb, len(TERMS))), z((n, nb)), z((n, env.nu)), z((n, env.nu)))
        (_, _, fall_t, cause, tsum, tbin, cbin, jerr, jabs), _ = jax.lax.scan(
            body, init, (jnp.arange(steps), jax.random.split(k1, steps)))
        return dict(fall_t=fall_t, cause=cause, tsum=tsum, tbin=tbin, cbin=cbin, jerr=jerr, jabs=jabs)

    return run


def make_chunk(env, chunk, nb, act_apply):
    """Batched evaluation (protocol batch > 0): run(actor, carry, t0, key, tables) advances a batch's carry (the scan
    carry of make_rollout) by `chunk` steps from step t0."""
    @jax.jit
    def run(actor, carry, t0, key, tables):
        f = batched(env, tables)
        n = carry[1].shape[0]
        body = _step_fn(f, f["env"], actor, act_apply, n)
        carry, _ = jax.lax.scan(body, carry, (t0 + jnp.arange(chunk), jax.random.split(key, chunk)))
        return carry

    @jax.jit
    def init(frames, key, tables):
        f = batched(env, tables)
        n = frames.shape[0]
        z = jnp.zeros
        state = f["reset"](jax.random.split(key, n), frames)
        return (state, jnp.ones(n, bool), jnp.full(n, -1), jnp.zeros(n, jnp.int32), z((n, len(TERMS))),
                z((n, nb, len(TERMS))), z((n, nb)), z((n, env.nu)), z((n, env.nu)))

    return init, run


def batch_plan(lengths, batch):
    """Groups of clip indices, sorted by length (longest first, stably), each padded to `batch` by repeating its last
    clip: [(clips scored, indices (batch,))]."""
    order = np.argsort(-np.asarray(lengths), kind="stable")
    out = []
    for i in range(0, len(order), batch):
        g = order[i:i + batch]
        out.append((len(g), np.concatenate([g, np.repeat(g[-1:], batch - len(g))])))
    return out


def subset_names(names, k, seed=0):
    """A fixed random sample of k clip names (sorted), the screen of protocol subset = k."""
    return sorted(np.random.RandomState(seed).choice(sorted(names), k, replace=False).tolist())


def summarize(res, env, names):
    full_len = env.lengths - 1
    fall_t = np.asarray(res["fall_t"])
    nal = np.where(fall_t > 0, fall_t, full_len)
    tsum = np.asarray(res["tsum"])
    tmax = np.array([abs(env.weights[t]) * DT for t in TERMS])
    tmax = np.where(tmax > 0, tmax, 1.0)
    out = {
        "full_norm_return": float((tsum.sum(1) / (full_len * env.max_reward)).mean()),
        "alive_frac": float((nal / full_len).mean()),
        "failed_frac": float((fall_t > 0).mean()),
        "failed_clips": int((fall_t > 0).sum()),
        "fall_cause_counts": {c: int(((fall_t > 0) & (np.asarray(res["cause"]) == v)).sum())
                              for c, v in (("height", 1), ("tilt", 2), ("both", 3), ("nonfinite", 0))},
        "term_frac_alive": {t: float(tsum[:, i].sum() / nal.sum() / tmax[i]) for i, t in enumerate(TERMS)},
        "return_per_alive_step": float(tsum.sum() / nal.sum() / env.max_reward),
    }
    cb = np.asarray(res["cbin"]).sum(0)
    tb = np.asarray(res["tbin"]).sum(0)
    keep = cb > 0
    out["bins_s"] = (np.nonzero(keep)[0] * BIN * DT).tolist()
    out["bins_alive"] = cb[keep].tolist()
    out["term_frac_by_bin"] = {t: (tb[keep, i] / cb[keep] / tmax[i]).round(4).tolist() for i, t in enumerate(TERMS)}
    nal_s = np.maximum(nal, 1)[:, None]
    out["joint_signed_err"] = (np.asarray(res["jerr"]) / nal_s).mean(0).round(4).tolist()
    out["joint_abs_err"] = (np.asarray(res["jabs"]) / nal_s).mean(0).round(4).tolist()
    track = [i for i, t in enumerate(TERMS) if env.weights[t] > 0]
    pct = {TERMS[i]: tsum[:, i] / np.maximum(nal, 1) / tmax[i] for i in track}
    out["per_clip"] = [{"clip": names[i], "alive_frac": round(float(nal[i] / full_len[i]), 4),
                        "terms": {t: round(float(v[i]), 4) for t, v in pct.items()},
                        "fall_s": round(float(fall_t[i]) * DT, 2) if fall_t[i] > 0 else None,
                        "cause": int(res["cause"][i]) if fall_t[i] > 0 else None,
                        "return": round(float(tsum[i].sum() / (full_len[i] * env.max_reward)), 4)}
                       for i in range(len(names))]
    return out


class TrackingEvaluator:
    """evaluate(actor_params) -> summary dict, compiled once for the library. wrap: optional env -> env applied to the
    evaluation env with its physics (a task whose actor sees another observation layout of the same episodes)."""

    def __init__(self, task, protocol, actor_spec, lib=None, wrap=None, share=None):
        import dataclasses

        from ...nets import actor as actor_net
        assert protocol["family"] == "tracking", protocol
        assert protocol.get("starts", "clip_starts") == "clip_starts", protocol
        if protocol.get("dataset", task.cfg.dataset) != task.cfg.dataset:
            raise ValueError(f"protocol {protocol['name']} evaluates on {protocol['dataset']}, the run trains on "
                             f"{task.cfg.dataset}")
        cfg = dataclasses.replace(task.cfg, solver_iterations=int(protocol["solver_iterations"]),
                                  physics=protocol["physics"],
                                  ref_vel_point=protocol.get("ref_vel_point", task.cfg.ref_vel_point),
                                  library=protocol.get("library", task.cfg.library))
        etask = type(task)(cfg)
        self.batch = int(protocol.get("batch", 0))
        subset = int(protocol.get("subset", 0))
        share = share if (share is not None and cfg.library == "compact" and not subset
                          and getattr(share, "TABLES", None) == CompactTrackingEnv.TABLES) else None
        if lib is None and share is None:
            lib = etask.library()
        if subset:
            from . import bones_seed
            if not hasattr(lib, "lengths"):
                raise ValueError("protocol subset: a compact library (bones_seed)")
            lib = bones_seed.subset(lib, subset_names(lib.names, subset))
        env = etask.make_env(lib, eval_mode=True, share=share)
        self.names = env.lib_names
        n = min(self.batch, len(env.starts)) if self.batch else len(env.starts)
        if protocol["physics"] == "warp":
            etask.attach_physics(env, (n,), train=False)
        else:
            etask.attach_physics(env, (n,), train=True)
        if wrap is not None:
            env = wrap(env)
        self.env, self.protocol = env, protocol
        spec = dataclasses.replace(actor_spec, precision=protocol.get("precision", "fp32"))
        self.act_apply = actor_net.make(spec)[0]
        self.steps = int(env.lengths.max() - 1)
        self.key = jax.random.PRNGKey(int(protocol.get("seed", 1)))
        if self.batch:
            self.chunk = int(protocol.get("chunk", 200))
            self.nb = self.steps // BIN + 1
            self.plan = batch_plan(env.lengths, n)
            self.init_fn, self.chunk_fn = make_chunk(env, self.chunk, self.nb, self.act_apply)
        else:
            self.fn = make_rollout(env, self.steps, self.act_apply)
            self.starts = jnp.asarray(env.starts.astype(np.int32))

    def evaluate(self, actor):
        with jax.default_matmul_precision("highest"):
            if self.batch:
                res = self._evaluate_batched(actor)
            else:
                res = jax.device_get(self.fn(actor, self.starts, self.key, self.env.tables()))
        out = summarize(res, self.env, self.names)
        if self.protocol.get("per_clip", "json") == "sidecar":  # per-clip arrays go to a sidecar file (write_sidecar)
            out.pop("per_clip")
            self.last_per_clip = per_clip_arrays(res, self.env, self.names)
        return out

    def _evaluate_batched(self, actor):
        """Every clip once in length-sorted batches of protocol batch envs, each stepped in chunks of protocol chunk
        steps until all of its clips have ended; the results in the library's clip order."""
        env, tables = self.env, self.env.tables()
        k_reset, k_run = jax.random.split(self.key)
        starts = env.starts.astype(np.int32)
        n_clips = len(starts)
        res = None
        for b, (n_real, idx) in enumerate(self.plan):
            carry = self.init_fn(jnp.asarray(starts[idx]), jax.random.fold_in(k_reset, b), tables)
            steps = int(env.lengths[idx[:n_real]].max() - 1)
            for c in range((steps + self.chunk - 1) // self.chunk):
                carry = self.chunk_fn(actor, carry, jnp.int32(c * self.chunk),
                                      jax.random.fold_in(jax.random.fold_in(k_run, b), c), tables)
                if not bool(jnp.any(carry[1][:n_real])):
                    break
            got = jax.device_get(dict(zip(("fall_t", "cause", "tsum", "tbin", "cbin", "jerr", "jabs"), carry[2:])))
            if res is None:
                res = {k: np.zeros((n_clips,) + v.shape[1:], v.dtype) for k, v in got.items()}
            for k, v in got.items():
                res[k][idx[:n_real]] = v[:n_real]
        return res


def per_clip_arrays(res, env, names):
    """Per-clip arrays of an evaluation (for a sidecar .npz): names, normalised return, failed, length, fall step,
    fall cause."""
    full_len = env.lengths - 1
    fall_t = np.asarray(res["fall_t"])
    tsum = np.asarray(res["tsum"])
    return dict(names=np.asarray(names), norm_return=(tsum.sum(1) / (full_len * env.max_reward)).astype(np.float32),
                failed=fall_t > 0, length=np.asarray(env.lengths, np.int32), fall_t=fall_t.astype(np.int32),
                cause=np.asarray(res["cause"], np.int8))
