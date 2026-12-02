"""The hoi family on a small synthetic clip (CPU; needs the Menagerie G1 and NablaEngine's kinematics, no GPU): the
task interface, the required reward options, the contact features and the backward-surrogate interface, observation
blocks chosen by config, start samplers, the clip converter and the WM state."""

import copy
import dataclasses
import tomllib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nablapo.data import menagerie_dir
from nablapo.tasks import registry

SCENE = menagerie_dir() / "unitree_g1" / "scene_mjx.xml"
DEMO = Path(__file__).resolve().parents[1] / "configs" / "demos" / "hoi_box.toml"
DEMO_REWARD = tomllib.loads(DEMO.read_text())["task"]["reward"]  # the demo states the recommended defaults explicitly
pytestmark = [pytest.mark.skipif(not SCENE.exists(), reason="no Menagerie G1 ($MENAGERIE_DIR)"),
              pytest.mark.skipif(__import__("importlib").util.find_spec("nablaengine") is None,
                                 reason="no NablaEngine")]


def _cfg(**kw):
    """A HoiConfig with the demo's reward options."""
    from nablapo.tasks.hoi.config import HoiConfig, HoiReward
    return HoiConfig(reward=HoiReward(**DEMO_REWARD), **kw)


def synthetic_library(T=30):
    from nablapo.tasks.g1 import model as g1
    from nablapo.tasks.hoi import motion, scene
    m, _ = g1.build_model(SCENE)
    q0 = g1.default_pose(m)
    q = np.zeros((T, 7 + 29 + 7), np.float32)
    q[:, 2], q[:, 3], q[:, 7:36] = 0.79, 1.0, q0
    q[:, 36] = 0.6 + 0.01 * np.arange(T)  # the box ahead of the robot, sliding slowly
    q[:, 38], q[:, 39] = scene.BOX_HALF[2], 1.0
    v = np.zeros((T, 41), np.float32)
    v[:, 35] = 0.5
    qs, vs = np.concatenate([q, q]), np.concatenate([v, v])
    last = np.concatenate([np.full(T, T - 1), np.full(T, 2 * T - 1)])
    return motion.HoiLibrary(qs, vs, last, ["a", "b"], np.array([0, T]), 50.0, {})


@pytest.fixture(scope="module")
def lib():
    return synthetic_library()


@pytest.fixture(scope="module")
def env(lib):
    from nablapo.tasks.hoi.env import HoiEnv
    return HoiEnv(lib, _cfg(residual_action=True, obs_applied_action=True), SCENE)


def test_registered():
    assert "hoi" in registry.names()
    assert registry.get("hoi").Config().family == "hoi"


def test_interface(env):
    e = env.bind(env.tables())
    n = 3
    s = jax.vmap(e.reset)(jax.random.split(jax.random.PRNGKey(0), n), jnp.array([0, 5, 31]))
    h, g = jax.vmap(e.policy_obs)(s, jax.random.split(jax.random.PRNGKey(1), n))
    assert h.shape == (n, env.obs.hist_dim) and g.shape == (n, env.obs.goal_dim)
    assert env.obs.hist_dim == 10 * 93 + 9 + 6 + env.n_pairs + 1
    assert env.obs.goal_dim == 680 + 6 + 45 + 5 * env.n_pairs
    assert jax.vmap(e.critic_obs)(s).shape == (n, env.obs.critic_dim)
    assert jax.vmap(e.hazard_features)(s).shape == (n, 2 * len(env.hazard_thresholds))
    s2 = jax.vmap(e.restore)(env.compact(s))
    np.testing.assert_allclose(s2.aux["pos"], s.aux["pos"], atol=1e-6)
    r, terms = jax.vmap(e.reward)(s, s, jnp.zeros((n, env.action_dim)))
    assert set(terms) >= {"body_pos", "contact", "object_pos", "object_ori"} and np.all(np.isfinite(r))
    assert float(r[0]) == pytest.approx(float(env.max_reward), rel=0.05)  # on the reference: near the maximum
    assert not np.any(jax.vmap(e.terminated)(s))
    assert not np.any(jax.vmap(e.truncated)(s))
    # a step's bookkeeping without the engine: the reference's next state
    f2 = s.index + 1
    s3 = e._finish(s, f2, jnp.zeros((n, env.nu)), e.ref_qpos[f2], e.ref_qvel[f2], s.warm, s.force, s.touch)
    assert s3.index.tolist() == f2.tolist() and s3.ep.tolist() == [1, 1, 1] and not np.any(s3.bad)
    assert float(env.max_reward) == pytest.approx(0.02 * 7.0)


def test_object_termination(env):
    e = env.bind(env.tables())
    s = e.reset(jax.random.PRNGKey(0), jnp.int32(3))
    q = s.qpos.at[env.qa].add(0.6)  # the box 0.6 m off its reference (termination.object_pos 0.5)
    assert bool(e.terminated(e.restore({**env.compact(s), "qpos": q})))


def test_contact_features(env):
    e = env.bind(env.tables())
    s = jax.vmap(e.reset)(jax.random.split(jax.random.PRNGKey(0), 2), jnp.array([0, 1]))
    cf = e.contact_features(s)
    assert cf["dist"].shape == (2, env.n_pairs) and cf["normal"].shape == (2, env.n_pairs, 3)
    assert set(cf) == {"dist", "normal", "force", "contact"}
    # the hand-box distance: the box is 0.6 m ahead, the hands at about 0.3 m
    assert np.all(np.asarray(cf["dist"][:, 0]) > 0.0)

    q = s.qpos
    g = jax.grad(lambda q_: jnp.sum(e.contact_features(jax.vmap(e.restore)({**env.compact(s), "qpos": q_}))["contact"]))(q)
    assert float(jnp.abs(g).sum()) == 0.0  # the exact indicator: no gradient


def test_no_per_update_tables(lib):
    from nablapo.tasks.hoi.task import HoiTask
    t = HoiTask(_cfg())
    t._env = t.make_env(lib)
    assert t.on_update(0, t._env.tables(), None) == ({}, {})


def test_blocks_by_config(lib):
    from nablapo.tasks.hoi import Block, register_block
    from nablapo.tasks.hoi.config import HoiObs
    from nablapo.tasks.hoi.env import HoiEnv
    register_block("test_zero_block", Block(lambda e: 2, lambda e, s: jnp.zeros((s.index.shape[0], 2)), "zeros"))
    cfg = _cfg(obs=HoiObs(actor=("test_zero_block",), goal=("ref_frames",), critic=()))
    env = HoiEnv(lib, cfg, SCENE)
    assert env.obs.hist_dim == 930 + 2 and env.obs.goal_dim == 680
    e = env.bind(env.tables())
    s = e.reset(jax.random.PRNGKey(0), jnp.int32(0))
    h, g = e.policy_obs(s, None)
    assert h.shape == (932,) and g.shape == (680,)
    with pytest.raises(KeyError):
        HoiEnv(lib, dataclasses.replace(cfg, obs=HoiObs(actor=("no_such_block",))), SCENE)


def test_start_sampler_object_must_match_scene(lib):
    from nablapo.tasks.hoi import register_start
    from nablapo.tasks.hoi.geometry import ObjectSpec
    from nablapo.tasks.hoi.task import HoiTask

    def big_box(env, key, frame, noise):
        o = env.obj0
        return env.rsi_qpos[frame], env.ref_qvel[frame], ObjectSpec(o.half * 1.5, o.center, o.rot, o.face_class)

    register_start("test_big_box", big_box)
    t = HoiTask(_cfg(start="test_big_box"))
    with pytest.raises(ValueError, match="object half"):
        t.check_starts(t.make_env(lib))
    t = HoiTask(_cfg())
    t.check_starts(t.make_env(lib))  # the built-in sampler passes


def test_contact_name_checks(lib):
    from nablapo.tasks.hoi.config import HoiContact
    from nablapo.tasks.hoi.env import HoiEnv
    with pytest.raises(ValueError, match="required"):
        HoiEnv(lib, _cfg(contact=HoiContact(required=("left_hand_collision", "no_such_geom"))), SCENE)
    with pytest.raises(ValueError, match="force_geoms"):
        HoiEnv(lib, _cfg(contact=HoiContact(geoms=("left_hand_collision",), required=())), SCENE)
    with pytest.raises(KeyError, match="backward surrogate"):
        HoiEnv(lib, _cfg(contact=HoiContact(backward_surrogate="no_such_surrogate")), SCENE)


def _in_contact_states(env):
    """Two states with the box placed on the left hand (pair 0 in contact) and the reference labelling contact."""
    e = env.bind({**env.tables(), "labels": jnp.ones_like(env.labels)})
    s = jax.vmap(e.reset)(jax.random.split(jax.random.PRNGKey(0), 2), jnp.array([0, 1]))
    hand = env.K.fk(env.o, s.qpos, None).xpos[:, int(env.K.geom_body[env.cg[0]])]
    q = s.qpos.at[:, env.qa:env.qa + 3].set(hand)
    return e, jax.vmap(e.restore)({**env.compact(s), "qpos": q})


def test_contact_indicator_in_contact(env):
    e, s = _in_contact_states(env)
    x = np.asarray(e.contact_features(s)["contact"])
    assert x[0, 0] == 1.0 and np.any(x == 0.0)  # the left hand in contact, other pairs not
    f2 = s.index + 1
    a = jnp.zeros((2, env.nu))
    s0 = s._replace(miss=jnp.full(2, 3.0))
    m = e._finish(s0, f2, a, s.qpos, s.qvel, s.warm, s.force, s.touch).miss
    assert np.all(np.asarray(m) == 0.0)  # a required pair is in contact: the count resets


def _with_surrogate(e, name):
    e2 = copy.copy(e)
    e2.cfg = dataclasses.replace(e.cfg, contact=dataclasses.replace(e.cfg.contact, backward_surrogate=name))
    return e2


def test_backward_surrogate(env):
    """A registered surrogate: the forward is the exact indicator bitwise, the derivative is the surrogate's, and with
    no surrogate the contact features trace to the exact indicator alone."""
    from nablapo.tasks.hoi import register_backward_surrogate
    d0 = env.cfg.contact.label_dist

    def toy(env_, st, exact):
        return jnp.exp(-st.aux["d"])

    register_backward_surrogate("test_toy_exp", toy)
    with pytest.raises(ValueError, match="already registered"):
        register_backward_surrogate("test_toy_exp", toy)
    e, s = _in_contact_states(env)
    e2 = _with_surrogate(e, "test_toy_exp")
    exact = e.contact_features(s)["contact"]
    x = np.asarray(exact)
    assert x[0, 0] == 1.0 and np.any(x == 0.0)
    soft = np.asarray(toy(e, s, exact))
    assert np.any((soft != 1.0) & (x == 1.0))  # values where a naive x - sg(s) + s may round off 1

    # forward: bitwise equal to the exact indicator, eager, jitted and under value_and_grad
    c2 = e2.contact_features(s)["contact"]
    assert c2.dtype == exact.dtype
    np.testing.assert_array_equal(np.asarray(c2), x)
    np.testing.assert_array_equal(np.asarray(jax.jit(lambda st: e2.contact_features(st)["contact"])(s)), x)
    w = jax.random.normal(jax.random.PRNGKey(3), exact.shape)

    def objective(ee, fn):
        return lambda q_: jnp.sum(w * fn(ee, jax.vmap(ee.restore)({**env.compact(s), "qpos": q_})))

    feat = lambda ee, st: ee.contact_features(st)["contact"]  # noqa: E731
    val, g2 = jax.value_and_grad(objective(e2, feat))(s.qpos)
    assert float(val) == float(objective(e, feat)(s.qpos))
    # backward: the surrogate's derivative (and the exact indicator alone has none)
    g_toy = jax.grad(objective(e, lambda ee, st: toy(ee, st, None)))(s.qpos)
    assert float(jnp.abs(g_toy).sum()) > 0.0
    np.testing.assert_allclose(np.asarray(g2), np.asarray(g_toy), rtol=1e-6, atol=0.0)
    assert float(jnp.abs(jax.grad(objective(e, feat))(s.qpos)).sum()) == 0.0
    t = jax.random.normal(jax.random.PRNGKey(4), s.qpos.shape)
    _, jt2 = jax.jvp(objective(e2, feat), (s.qpos,), (t,))
    _, jt = jax.jvp(objective(e, lambda ee, st: toy(ee, st, None)), (s.qpos,), (t,))
    np.testing.assert_allclose(float(jt2), float(jt), rtol=1e-6)
    # the contact-absence count reads the same forward values
    s0 = s._replace(miss=jnp.full(2, 3.0))
    args = (s.index + 1, jnp.zeros((2, env.nu)), s.qpos, s.qvel, s.warm, s.force, s.touch)
    np.testing.assert_array_equal(np.asarray(e2._finish(s0, *args).miss), np.asarray(e._finish(s0, *args).miss))
    # off: the same trace as the exact indicator alone
    off = str(jax.make_jaxpr(lambda st: e.contact_features(st)["contact"])(s))
    ref = str(jax.make_jaxpr(lambda st: (st.aux["d"] < d0).astype(jnp.float32))(s))
    assert off == ref


def test_nonfinite_world_is_masked(env):
    from nablapo.tasks.hoi import blocks
    e = env.bind(env.tables())
    s = jax.vmap(e.reset)(jax.random.split(jax.random.PRNGKey(0), 2), jnp.array([0, 1]))
    f2 = s.index + 1
    q2 = e.ref_qpos[f2].at[0, 3].set(jnp.nan)
    w2 = s.warm.at[0].set(jnp.nan)
    force = jnp.ones((2, env.n_pairs)).at[0].set(jnp.nan)
    touch = jnp.ones((2, 2), bool)

    def run(q2):
        s2 = e._finish(s, f2, jnp.zeros((2, env.nu)), q2, e.ref_qvel[f2], w2, force, touch)
        return s2, jnp.sum(jax.vmap(e.critic_obs)(s2)) + jnp.sum(jax.vmap(e.reward)(s, s2, jnp.zeros((2, env.nu)))[0])

    s2, tot = run(q2)
    assert bool(s2.bad[0]) and not bool(s2.bad[1])
    for x in (s2.force, s2.warm, blocks.object_force(e, s2), jax.vmap(e.critic_obs)(s2),
              *e.contact_features(s2).values()):
        assert np.all(np.isfinite(np.asarray(x)))
    assert not np.any(np.asarray(s2.touch[0])) and np.all(np.asarray(s2.touch[1]))
    assert np.isfinite(float(tot))
    g = jax.grad(lambda q: run(q)[1])(q2)
    assert np.all(np.isfinite(np.asarray(g)))


def test_object_termination_off(lib):
    from nablapo.tasks.hoi.config import HoiTermination
    from nablapo.tasks.hoi.env import HoiEnv
    env = HoiEnv(lib, _cfg(termination=HoiTermination(object_pos=(0.0,), object_tilt_deg=(0.0,))), SCENE)
    e = env.bind(env.tables())
    s = e.reset(jax.random.PRNGKey(0), jnp.int32(3))
    q = s.qpos.at[env.qa].add(0.6)
    assert not bool(e.terminated(e.restore({**env.compact(s), "qpos": q})))


def test_converter():
    from nablapo.tasks.hoi import motion
    T, fps = 31, 30.0
    raw = np.zeros((T, 43))
    raw[:, 0], raw[:, 36] = 1.0, 1.0  # identity quaternions (w first)
    raw[:, 4] = np.arange(T) / fps * 0.5  # base x at 0.5 m/s
    q, v = motion.process_clip(raw, fps)
    assert q.shape == (51, 43) and v.shape == (51, 41)
    np.testing.assert_allclose(q[:, 0], np.arange(51) * 0.02 * 0.5, atol=1e-9)
    np.testing.assert_allclose(v[1:-1, 0], 0.5, atol=1e-9)
    np.testing.assert_allclose(q[:, 3], 1.0) and np.testing.assert_allclose(q[:, 39], 1.0)


def test_wm_state(env):
    from nablapo.wm import models
    mjm, naux, dt = env.wm_layout()
    L = models.Layout(mjm, naux, dt)
    e = env.bind(env.tables())
    s = jax.vmap(e.reset)(jax.random.split(jax.random.PRNGKey(0), 2), jnp.array([0, 1]))
    x = e.wm_vec(s)
    assert x.shape == (2, L.ns)
    q, v = e._wm_unvec(x, s.index)
    np.testing.assert_allclose(np.asarray(q), np.asarray(s.qpos), atol=1e-6)
    np.testing.assert_allclose(np.asarray(v), np.asarray(s.qvel), atol=1e-6)
    s2 = e.wm_replace(s, x)
    np.testing.assert_allclose(np.asarray(s2.qpos), np.asarray(s.qpos), atol=1e-6)
    assert e.survival(s).shape == (2,)


def test_demo_configs_resolve():
    from nablapo.config import load_config
    root = Path(__file__).resolve().parents[1] / "configs" / "demos"
    c = load_config(root / "hoi_box.toml", extensions=False)
    assert c.task.family == "hoi" and c.task.residual_action and c.task.obs_applied_action
    assert c.learner.window.term_penalty_offsets == (0.08, 0.10)
    assert c.task.engine_cone_mu == 0.0  # exact gradients
    cs = c.task.contact_starts
    assert cs.enabled and (cs.tol, cs.max_penetration, cs.max_speed, cs.settle_substeps) == (0.03, 0.03, 2.0, 4)
    w = load_config(root / "hoi_box_wm.toml", extensions=False)
    assert w.wm.mode == "backward" and w.task == c.task
