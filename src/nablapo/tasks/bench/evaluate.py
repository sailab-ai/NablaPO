"""Bench evaluation: the deterministic policy in the training environment from the task's own resets, for the task's
episode length; the mean undiscounted return (an episode stops counting at a termination)."""

import dataclasses

import jax
import jax.numpy as jnp


class BenchEvaluator:
    def __init__(self, task, protocol, actor_spec):
        from ...nets import actor as actor_net
        self.env = task.make_env()
        self.n = int(protocol.get("envs", 128))
        self.key = jax.random.PRNGKey(int(protocol.get("seed", 1)))
        self.act_apply = actor_net.make(dataclasses.replace(actor_spec, precision=protocol.get("precision",
                                                                                                actor_spec.precision)))[0]
        self.names = [task.cfg.env]
        env, n = self.env, self.n

        @jax.jit
        def run(actor, key):
            s = env.batch_reset(key, n)

            def body(c, _):
                s, ret, alive = c
                o, g = env.policy_obs(s)
                a = jnp.clip(self.act_apply(actor, o, g), -1.0, 1.0)
                u = env.lo + (a + 1.0) * 0.5 * (env.hi - env.lo)
                ts2 = env.task.step(s.ts, u)
                r = jnp.nan_to_num(env.task.reward(ts2, u, s.ts)[0])
                s2 = s._replace(ts=ts2)
                ret = ret + jnp.where(alive, r, 0.0)
                alive = alive & ~env.terminated(s2)
                return (s2, ret, alive), None
            (_, ret, alive), _ = jax.lax.scan(body, (s, jnp.zeros(n), jnp.ones(n, bool)), None, length=env.time_limit)
            return jnp.mean(ret), jnp.std(ret), jnp.mean(alive)
        self.fn = run

    def evaluate(self, actor):
        m, sd, al = jax.device_get(self.fn(actor, self.key))
        return {"return": float(m), "return_std": float(sd), "alive_frac": float(al), "episodes": self.n}
