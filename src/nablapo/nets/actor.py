"""Actors. enc_dec: a goal encoder maps the static part of the goal to a latent code z = tanh(.), and a decoder maps
[z, history, goal tail] to the action; the goal tail (ObsLayout.decoder_tail entries at the end of the goal) bypasses
the encoder. mlp: one MLP on [history, goal]. With input_norm, [history, goal] is normalised by the running statistics
carried in the parameter "obs_norm" (not trained: the trainer writes them; for mlp actors the critic normaliser's
statistics, for enc_dec actors an EMA of the policy observations, learner.actor.input_ema)."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .mlp import mlp_apply, mlp_init, with_precision


@dataclass(frozen=True)
class ActorSpec:
    """Static description of an actor (what policy_spec.json serialises as `network`)."""
    family: str            # "enc_dec" or "mlp"
    hist_dim: int
    goal_dim: int
    action_dim: int
    hidden: tuple = (2048, 1024, 512, 256)
    latent: int = 32
    decoder_tail: int = 0
    out_scale: float = 0.01
    activation: str = "elu"
    precision: str = "tf32"
    init: str = "orthogonal"
    norm: str = "none"
    input_norm: bool = False       # [history, goal] normalised by p["obs_norm"]
    input_norm_eps: float = 1e-8


def init(key, spec: ActorSpec):
    if spec.family == "mlp":
        p = {"net": mlp_init(key, [spec.hist_dim + spec.goal_dim, *spec.hidden, spec.action_dim],
                             out_scale=spec.out_scale, init=spec.init, norm=spec.norm)}
        if spec.input_norm:
            d = spec.hist_dim + spec.goal_dim
            p["obs_norm"] = (jnp.zeros(d), jnp.ones(d))
        return p
    assert spec.family == "enc_dec", spec.family
    ke, kd = jax.random.split(key)
    k = spec.decoder_tail
    p = dict(enc=mlp_init(ke, [spec.goal_dim - k, *spec.hidden, spec.latent], init=spec.init, norm=spec.norm),
             dec=mlp_init(kd, [spec.latent + spec.hist_dim + k, *spec.hidden, spec.action_dim],
                          out_scale=spec.out_scale, init=spec.init, norm=spec.norm))
    if spec.input_norm:
        d = spec.hist_dim + spec.goal_dim
        p["obs_norm"] = (jnp.zeros(d), jnp.ones(d))
    return p


def make(spec: ActorSpec):
    """(apply, encode, decode) for the spec, each under its matmul precision:
    apply(p, hist, goal) -> action; encode(p, goal_static) -> z; decode(p, z, hist, goal_tail) -> action (enc_dec
    only; None for mlp)."""
    mlp = lambda params, x: mlp_apply(params, x, spec.activation, spec.norm, spec.precision)  # noqa: E731
    w = lambda f: with_precision(spec.precision, f)  # noqa: E731
    if spec.family == "mlp":
        def apply_mlp(p, hist, goal):
            x = jnp.concatenate([hist, goal], -1)
            if spec.input_norm:
                mean, var = jax.lax.stop_gradient(p["obs_norm"])
                x = jnp.clip((x - mean) / jnp.sqrt(var + spec.input_norm_eps), -10.0, 10.0)
            return mlp(p["net"], x)
        return w(apply_mlp), None, None
    k = spec.decoder_tail

    def encode(p, goal_static):
        return jnp.tanh(mlp(p["enc"], goal_static))

    def decode(p, z, hist, tail):
        parts = [z, hist] + ([tail] if k else [])
        return mlp(p["dec"], jnp.concatenate(parts, -1))

    def apply(p, hist, goal):
        if spec.input_norm:
            mean, var = jax.lax.stop_gradient(p["obs_norm"])
            x = jnp.clip((jnp.concatenate([hist, goal], -1) - mean) / jnp.sqrt(var + spec.input_norm_eps), -10.0, 10.0)
            hist, goal = x[..., :hist.shape[-1]], x[..., hist.shape[-1]:]
        if k:
            return decode(p, encode(p, goal[..., :-k]), hist, goal[..., -k:])
        return decode(p, encode(p, goal), hist, None)

    return w(apply), w(encode), w(decode)
