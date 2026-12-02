"""HOI evaluation: per clip, the deterministic actor from the clip's first frame in `envs` environments (the reset
perturbation and first-observation noise on as the protocol says, env 0 without), over the whole clip, no reward-side
resets.

Per clip: success (the task's success definition, task.success: no fall, and at every step the object position and
orientation errors below the clip's bounds), its position-only and late (last task.success.late_share of the clip)
variants, no_fall, alive_frac, object errors (mean, final, max), orientation and tilt angles, and the clip's return
(reward summed over the clip, a fall forfeiting the rest, over its maximum). The record's top-level values are the
means over clips.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np

from ...core.windows import batched
from .env import object_success


def make_rollout(env, steps, act_apply, n, reset_noise, obs_noise):
    @jax.jit
    def run(actor, ci, key, tables):
        f = batched(env, tables)
        e = f["env"]
        s0 = jnp.asarray(e.starts, jnp.int32)[ci]
        keys = jax.random.split(key, n)
        frames = jnp.full((n,), s0, jnp.int32)
        st = jax.vmap(lambda k, fr: e.reset_with(k, fr, reset_noise, obs_noise))(keys, frames)
        st0 = e.reset_with(keys[0], s0, False, False)
        st = jax.tree_util.tree_map(lambda x, y: x.at[0].set(y), st, st0)
        okeys = jax.random.split(jax.random.fold_in(key, 1), n)

        def body(c, _):
            st, up, ret = c
            hist, goal = f["policy_obs"](st, okeys)
            a = act_apply(actor, hist, goal)
            s2 = f["step"](st, a)
            r, _ = f["reward"](st, s2, a)
            dz, dtilt = e._robot_errors(s2)
            tc = e.cfg.termination
            up2 = up & ~((dz > tc.height) | (dtilt > tc.tilt)) & ~s2.bad
            ret = ret + jnp.where(up2, r, 0.0)
            e_p, th, tl = e.object_errors(s2)
            return (s2, up2, ret), dict(up=up2, e_p=e_p, th=th, tl=tl)

        (_, _, ret), o = jax.lax.scan(body, (st, jnp.ones(n, bool), jnp.zeros(n)), None, length=steps)
        return o, ret
    return run


def clip_metrics(env, o, ret, ci, late_share):
    T = int(env.lengths[ci]) - 1
    up, e_p, th, tl = (np.asarray(o[k])[:T] for k in ("up", "e_p", "th", "tl"))
    late_n = max(int(round(T * late_share)), 1)
    succ, succ_pos = object_success(env, up, e_p, th, ci)
    late, _ = object_success(env, up, e_p, th, ci, late_n)
    nup = np.maximum(up.sum(0), 1)
    mu = lambda x: float(np.mean(np.sum(np.where(up, x, 0.0), 0) / nup))  # noqa: E731
    mx = lambda x: float(np.mean(np.max(np.where(up, x, 0.0), 0)))  # noqa: E731
    alive_end = up[-1]
    return dict(success=float(np.mean(succ)), success_pos=float(np.mean(succ_pos)), success_late=float(np.mean(late)),
                no_fall=float(np.mean(alive_end)), alive_frac=float(np.mean(up.sum(0) / T)),
                object_err=mu(e_p), object_err_max=mx(e_p),
                object_err_final=float(np.sum(np.where(alive_end, e_p[-1], 0.0)) / max(alive_end.sum(), 1)),
                ori_deg=math.degrees(mu(th)), ori_max_deg=math.degrees(mx(th)), tilt_max_deg=math.degrees(mx(tl)),
                return_=float(np.mean(np.asarray(ret) / (T * env.max_reward))))


class HoiEvaluator:
    """evaluate(actor_params) -> summary dict, compiled once (the clip index traced)."""

    def __init__(self, task, protocol, actor_spec, env):
        import dataclasses

        from ...nets import actor as actor_net
        assert protocol["family"] == "hoi", protocol
        assert protocol.get("starts", "clip_starts") == "clip_starts", protocol
        if protocol.get("physics", "engine") != "engine":
            raise ValueError(f"hoi evaluation: physics {protocol['physics']!r} is not supported (engine)")
        env = task.eval_env(env)
        self.solver_iterations = int(protocol.get("solver_iterations", env.cfg.solver_iterations))
        if self.solver_iterations != env.cfg.solver_iterations:
            env.step_fn = env.make_step_fn(self.solver_iterations)
        self.env, self.protocol = env, protocol
        self.names = env.lib_names
        self.n = int(protocol.get("envs", 256))
        spec = dataclasses.replace(actor_spec, precision=protocol.get("precision", "fp32"))
        act_apply = actor_net.make(spec)[0]
        self.steps = int(env.lengths.max() - 1)
        noise = bool(protocol.get("reset_noise", True))
        self.fn = make_rollout(env, self.steps, act_apply, self.n, noise, noise)
        self.key = jax.random.PRNGKey(int(protocol.get("seed", 1)))

    def evaluate(self, actor):
        env = self.env
        tables = env.tables()
        per, rows = {}, []
        with jax.default_matmul_precision("highest"):
            for ci, name in enumerate(self.names):
                o, ret = jax.device_get(self.fn(actor, jnp.int32(ci), jax.random.fold_in(self.key, ci), tables))
                m = clip_metrics(env, o, ret, ci, env.cfg.success.late_share)
                m["return"] = m.pop("return_")
                per[name] = m
                rows.append(m)
        out = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        out["failed_clips"] = int(sum(r["success"] < 0.5 for r in rows))
        out["physics"] = {"backend": "engine", "solver_iterations": self.solver_iterations}
        out["per_clip"] = per
        return out
