"""The critic: an MLP on the (normalised) critic observation."""

from .mlp import mlp_apply, mlp_init, with_precision


def init(key, in_dim, hidden, init="orthogonal", norm="none", out_scale=1.0):
    return mlp_init(key, [in_dim, *hidden, 1], out_scale=out_scale, init=init, norm=norm)


def make(precision="tf32", activation="elu", norm="none"):
    """apply(params, x) -> (n,) values."""
    return with_precision(precision, lambda p, x: mlp_apply(p, x, activation, norm, precision)[..., 0])
