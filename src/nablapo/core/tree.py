"""Pytree helpers: batched selects and the skip mask of leaves a select may leave alone."""

import jax
import jax.numpy as jnp
import numpy as np


def tree_where(mask, a, b):
    """Per-env select of two batched pytrees (mask: (n,))."""
    return jax.tree_util.tree_map(
        lambda x, y: jnp.where(mask.reshape(mask.shape + (1,) * (x.ndim - mask.ndim)), x, y), a, b)


def select(mask, a, b, skip=None):
    """tree_where(mask, a, b), keeping b's value at the leaves `skip` marks (leaves equal in a and b and across envs)."""
    if skip is None:
        return tree_where(mask, a, b)
    return jax.tree_util.tree_map(
        lambda s, x, y: y if s else jnp.where(mask.reshape(mask.shape + (1,) * (x.ndim - mask.ndim)), x, y),
        skip, a, b)


def skip_mask(x0, *others):
    """Per leaf of the batched pytree x0: True where it equals the same leaf of every pytree in others and is the
    same in every env (never for PRNG keys)."""
    def skippable(x, *ys):
        if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
            return False
        x, ys = np.asarray(x), [np.asarray(y) for y in ys]
        nan = x.dtype.kind == "f"
        return bool(all(np.array_equal(x, y, equal_nan=nan) for y in ys)
                    and np.array_equal(x, np.broadcast_to(x[:1], x.shape), equal_nan=nan))
    return jax.tree_util.tree_map(skippable, x0, *others)


def ema_update(avg, new, decay):
    """decay * avg + (1 - decay) * new on floating leaves; other leaves take new."""
    return jax.tree_util.tree_map(
        lambda x, y: (decay * x + (1.0 - decay) * y).astype(x.dtype) if jnp.issubdtype(x.dtype, jnp.floating) else y,
        avg, new)
