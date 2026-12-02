"""The phased regression schedule, the update-RMS clip, range-clipped targets, the critic's late epochs and skip guard,
the pre-exam scan and the world model's bf16x matmuls / unrolled loss (CPU)."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import optax

from nablapo.core import critic, targets, wm_play
from nablapo.core.config import CriticConfig, TargetConfig
from nablapo.nets import actor as actor_net
from nablapo.nets import critic as critic_net
from nablapo.wm import models


def test_phased_schedule_maps_steps_to_updates():
    base = lambda c: c / 6.0  # noqa: E731  the update index x 6 / 6: returns the update index
    f = targets.phased_schedule(base, (8, 10), 6)
    # 8 steps per update for 10 updates (80 steps), then 6 per update
    np.testing.assert_allclose([float(f(c)) for c in (0, 8, 79, 80, 86, 92)], [0, 1, 79 / 8, 10, 11, 12], rtol=1e-6)
    assert targets.phased_schedule(0.1, (8, 10), 6) == 0.1


def test_update_rms_clip():
    opt = optax.adam(lambda c: 0.01 * (c + 1))
    p = {"a": jnp.ones(4), "b": jnp.ones(2)}
    st = opt.init(p)
    u, st = opt.update({"a": jnp.ones(4), "b": jnp.ones(2)}, st, p)  # Adam's first step: |u| = lr(0) = 0.01
    u = {"a": u["a"] * 10.0, "b": u["b"]}
    out = targets.update_rms_clip(u, st, 3.0, lambda c: 0.01 * (c + 1), 0.0)
    np.testing.assert_allclose(jnp.sqrt(jnp.mean(out["a"] ** 2)), 0.03, rtol=1e-5)  # capped at 3 x lr(0)
    np.testing.assert_allclose(out["b"], u["b"])


def test_targets_clipped_to_shifted_range():
    spec = actor_net.ActorSpec("mlp", hist_dim=3, goal_dim=0, action_dim=2, hidden=(8,), init="he")
    apply, _, _ = actor_net.make(spec)
    actor = actor_net.init(jax.random.PRNGKey(0), spec)
    cfg = TargetConfig(enabled=True, steps=1, windows=1, step_rms=0.5, lr=0.0, batch=4, clip=0.0, clip_to_range=True)
    opt = optax.adam(0.0)
    buf = targets.init_buffer(cfg, 1, 2, 3, 0, 2, opt.init(actor))
    lim = (jnp.array([-1.0, -1.0]), jnp.array([1.0, 1.0]))
    upd = targets.make_update(cfg, 1, 2, 0.0, 0, jnp.ones(2), apply, opt, limits=lim)
    a_pi = jnp.array([[[0.9, 0.0], [0.9, 0.0]]])
    grad_a = -jnp.ones((1, 2, 2))
    outs = {"a_pi": a_pi, "hist": jnp.zeros((1, 2, 3), jnp.bfloat16), "goal": jnp.zeros((1, 2, 0), jnp.bfloat16),
            "a_shift": jnp.array([[[0.0, 0.0], [0.5, 0.0]]])}
    _, b2, _, _ = upd(actor, buf, grad_a, outs, jax.random.PRNGKey(1))
    np.testing.assert_allclose(b2["tgt"][0, 0], [[1.0, 0.5], [0.5, 0.5]], rtol=1e-6)  # row 1: range [-1.5, 0.5]


def _critic_setup(**kw):
    cfg = CriticConfig(hidden=(8,), epochs=3, minibatches=2, **kw)
    apply = critic_net.make("fp32", "elu", "none")
    c0 = critic_net.init(jax.random.PRNGKey(0), 4, cfg.hidden, cfg.init, cfg.norm, cfg.out_scale)
    opt = optax.adam(lambda c: 1e-3 / (1.0 + c))
    H, n = 4, 8
    k = jax.random.PRNGKey(2)
    outs = {"r": jax.random.normal(k, (H, n)), "term": jnp.zeros((H, n), bool), "done": jnp.zeros((H, n), bool),
            "v2": jnp.zeros((H, n)), "cobs": jax.random.normal(jax.random.fold_in(k, 1), (H, n, 4))}
    return cfg, apply, c0, opt, outs


def test_critic_late_epochs_skip_and_keep_the_schedule():
    cfg, apply, c0, opt, outs = _critic_setup(epochs_late=(1, 0))
    fit = critic.make_fit(cfg, 0.99, apply, opt)
    cn = critic.init_norm(4)
    key = jax.random.PRNGKey(3)
    c3, _, _, _, _ = fit(c0, opt.init(c0), cn, outs, key, jnp.int32(3))
    c1, s1, l1, _, _ = fit(c0, opt.init(c0), cn, outs, key, jnp.int32(1))
    full = critic.make_fit(dataclasses.replace(cfg, epochs_late=()), 0.99, apply, opt)
    cf, _, _, _, _ = full(c0, opt.init(c0), cn, outs, key)
    for a, b in zip(jax.tree_util.tree_leaves(c3), jax.tree_util.tree_leaves(cf)):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-7)  # all epochs live = the plain fit
    counts = [x for x in jax.tree_util.tree_leaves(s1) if jnp.issubdtype(x.dtype, jnp.integer)]
    assert counts and all(int(c) == 6 for c in counts)  # 3 epochs x 2 minibatches of step counts, 1 epoch computed
    assert np.isfinite(float(l1)) and not np.array_equal(jax.tree_util.tree_leaves(c1)[0], jax.tree_util.tree_leaves(c3)[0])


def test_critic_skip_guard():
    cfg, apply, c0, opt, outs = _critic_setup(skip_loss=1e-12)
    fit = critic.make_fit(cfg, 0.99, apply, opt)
    st0 = opt.init(c0)
    c, s, _, _, q = fit(c0, st0, critic.init_norm(4), outs, jax.random.PRNGKey(3))
    assert float(q[-1]) == 1.0
    for a, b in zip(jax.tree_util.tree_leaves((c, s)), jax.tree_util.tree_leaves((c0, st0))):
        np.testing.assert_array_equal(a, b)


def test_pre_exam_scan_and_todo():
    danger = np.array([[0.2, 0.5], [0.7, 1.2], [0.9, 0.1]])
    frames = np.array([[1, 11], [2, 12], [3, 13]])
    dmax, ff, pk = wm_play.pre_exam_scan(danger, frames, np.array([2, 20]), np.array([0, 10]))
    np.testing.assert_allclose(dmax, [0.7, 1.2])  # clip 0 ends at frame 2; clip 1 fails at its second step
    np.testing.assert_array_equal(ff, [-1, 12])
    np.testing.assert_array_equal(pk, [2, 12])
    ids = np.arange(10)
    assert len(wm_play.pre_exam_todo(np.zeros(10), np.zeros(10, bool), ids, 0, 4, 0.3)) == 10
    todo = wm_play.pre_exam_todo(np.where(ids == 7, 0.5, 0.0), np.ones(10, bool), ids, 1, 4, 0.3)
    np.testing.assert_array_equal(todo, [1, 5, 7, 9])


def test_wm_bf16x_matmuls_and_unroll():
    net = models.init_net(jax.random.PRNGKey(0), 6, (16, 16), 3, ln=True)
    net[-1]["w"] = 0.1 * jax.random.normal(jax.random.PRNGKey(1), net[-1]["w"].shape)
    x = jax.random.normal(jax.random.PRNGKey(2), (5, 6))
    y32, y16 = models.mlp(net, x), models.mlp(net, x, "bf16x")
    assert y16.dtype == jnp.float32 and not np.array_equal(y32, y16)
    np.testing.assert_allclose(y16, y32, atol=0.05)
    w = net[0]["w"]
    np.testing.assert_array_equal(models.dot(x, w, "bf16x"), jnp.dot(x.astype(jnp.bfloat16), w.astype(jnp.bfloat16),
                                                                     preferred_element_type=jnp.bfloat16).astype(jnp.float32))
