"""Deterministic probe rollouts from given reset-space indices (evaluation-guided resets)."""

import jax
import jax.numpy as jnp

from .windows import batched


def make_probe(env, steps, act_apply):
    """run(actor, starts (n,), tables) -> (alive steps, fell): the deterministic policy for `steps` steps in `env` (an
    evaluation env: no DR, no noise), alive until a termination or truncation."""
    @jax.jit
    def run(actor, starts, tables):
        f = batched(env, tables)
        n = starts.shape[0]
        state = f["reset"](jax.random.split(jax.random.PRNGKey(0), n), starts)

        def body(c, _):
            state, alive, nalive, failed = c
            hist, goal = f["policy_obs"](state, jax.random.split(state.key[0], n))
            s2 = f["step"](state, act_apply(actor, hist, goal))
            term = f["terminated"](s2)
            nalive = nalive + alive
            failed = failed | (alive & term)
            alive = alive & ~term & ~f["truncated"](s2)
            return (s2, alive, nalive, failed), None

        init = (state, jnp.ones(n, bool), jnp.zeros(n), jnp.zeros(n, bool))
        (_, _, nalive, failed), _ = jax.lax.scan(body, init, None, length=steps)
        return nalive, failed
    return run
