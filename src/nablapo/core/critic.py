"""The critic: TD(lambda) targets from the windows, its minibatch fit, and the running normaliser of its input."""

import jax
import jax.numpy as jnp
import optax


def init_norm(dim):
    """(mean, var, count) of a running normaliser."""
    return (jnp.zeros(dim), jnp.ones(dim), jnp.array(1e-4))


def normalize(norm, x, eps=1e-5):
    """(x - mean) / sqrt(var + eps), clipped to [-10, 10]."""
    return jnp.clip((x - norm[0]) / jnp.sqrt(norm[1] + eps), -10.0, 10.0)


def update_norm(norm, x, rate, kind="ema"):
    """Running mean / variance of x (rows): ema with update rate `rate`, or count = the exact running statistics of
    all rows so far (non-finite entries count as 0)."""
    m0, v0, c0 = norm
    if kind == "count":
        x = jnp.where(jnp.isfinite(x), x, 0.0)
        bm, bv, bc = x.mean(0), x.var(0), x.shape[0]
        tot = c0 + bc
        d = bm - m0
        return (m0 + d * bc / tot, (v0 * c0 + bv * bc + d ** 2 * c0 * bc / tot) / tot, tot)
    mean, sq = x.mean(0), (x ** 2).mean(0)
    return ((1 - rate) * m0 + rate * mean, (1 - rate) * v0 + rate * jnp.maximum(sq - mean ** 2, 1e-6), c0)


def td_lambda(r, term, done, v2, gamma, lam):
    """lambda-returns of (H, N) windows; v2 is the bootstrap value of the pre-reset next state of each step."""
    def back(g_next, x):
        r_t, term_t, done_t, v2_t = x
        boot = (1 - lam) * v2_t + lam * jnp.where(done_t, v2_t, g_next)
        g = r_t + gamma * (1.0 - term_t) * boot
        return g, g
    _, g = jax.lax.scan(back, v2[-1], (r, term.astype(r.dtype), done, v2), reverse=True)
    return g


def make_fit(cfg, gamma, critic_apply, opt):
    eps = cfg.norm_eps
    """fit(critic, opt_state, cnorm, outs, key) -> (critic, opt_state, loss, targets, [mse before, after, explained
    variance before, after]): cfg.epochs x cfg.minibatches Adam steps on the window's TD(lambda) targets, fit on the
    pre- or post-transition critic input (cfg.state)."""

    def fit(critic, st, cnorm, outs, key):
        tgt = td_lambda(outs["r"], outs["term"], outs["done"], outs["v2"], gamma, cfg.lam)
        xs = outs["cobs_pre" if cfg.state == "pre" else "cobs"]
        x = normalize(cnorm, xs.reshape(-1, xs.shape[-1]), eps)
        y = tgt.reshape(-1)
        m = x.shape[0]
        mb = m // cfg.minibatches

        def quality(c):
            err = critic_apply(c, x) - y
            mse = jnp.mean(err ** 2)
            return jnp.stack([mse, 1.0 - mse / (jnp.mean((y - y.mean()) ** 2) + 1e-12)])

        q0 = quality(critic)

        def loss_fn(c, xb, yb):
            return jnp.mean((critic_apply(c, xb) - yb) ** 2)

        def epoch(carry, k):
            perm = jax.random.permutation(k, m)

            def mini(carry, i):
                c, s = carry
                idx = jax.lax.dynamic_slice(perm, (i * mb,), (mb,))
                lb, g = jax.value_and_grad(loss_fn)(c, x[idx], y[idx])
                u, s = opt.update(g, s, c)
                return (optax.apply_updates(c, u), s), lb

            carry, ls = jax.lax.scan(mini, carry, jnp.arange(cfg.minibatches))
            return carry, ls.mean()

        (critic, st), ls = jax.lax.scan(epoch, (critic, st), jax.random.split(key, cfg.epochs))
        q = jnp.concatenate([q0, quality(critic)])[jnp.array([0, 2, 1, 3])]
        return critic, st, ls.mean(), tgt, q

    return fit
