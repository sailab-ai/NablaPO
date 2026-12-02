"""The joystick task: term and DR declarations, the gait clock, the TaskEnv on CPU (needs the Menagerie G1 for the env
tests), the push increment and the mirror maps."""

import dataclasses
import tomllib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nablapo.data import menagerie_dir
from nablapo.tasks import registry
from nablapo.tasks.g1 import dr as g1dr
from nablapo.tasks.joystick import gait
from nablapo.tasks.joystick.config import JoystickConfig, JoystickReward

ROOT = Path(__file__).resolve().parents[1]
SCENE = menagerie_dir() / "unitree_g1" / "scene_mjx.xml"
needs_g1 = pytest.mark.skipif(not SCENE.exists(), reason="no Menagerie G1 ($MENAGERIE_DIR)")
GENERIC = ("push", "kp_scale", "action_delay", "friction", "enc_bias", "com", "obs_noise", "reset_noise")


def test_registered():
    assert "joystick" in registry.names()
    T = registry.get("joystick")
    assert T.Config().family == "joystick" and T.actor_family == "enc_dec"


def test_term_declarations():
    T = registry.get("joystick")
    names = [t.name for t in T.reward_terms]
    assert names == [f.name for f in dataclasses.fields(JoystickReward)]
    assert all(t.weight == 0.0 and t.help for t in T.reward_terms)  # neutral code defaults: every term off
    assert {t.name for t in T.termination_terms} == {"height", "tilt"}


def test_dr_declarations():
    assert g1dr.DR_NAMES == GENERIC
    T = registry.get("joystick")
    assert tuple(t.name for t in T.dr_terms) == GENERIC
    d = g1dr.G1DR()
    assert all(getattr(d, n) == "off" for n in GENERIC)  # DR off unless a config turns it on
    assert all(t.help and t.site in ("episode", "ctrl", "obs", "reset", "post_step", "pre_physics") for t in T.dr_terms)


def test_demo_lists_every_dr_term():
    cfg = tomllib.loads((ROOT / "configs" / "demos" / "joystick_early.toml").read_text())
    assert set(cfg["task"]["dr"]) >= set(GENERIC)
    assert all(cfg["task"]["dr"][n] == "on" for n in GENERIC)
    assert cfg["task"]["commands"]["vx"] == [-0.8, 1.2]


def test_dr_samples():
    k = jax.random.PRNGKey(0)
    ks = jax.random.split(k, 200)
    f = jax.vmap(lambda kk: g1dr.sample_friction(kk, (0.3, 1.2)))(ks)
    assert float(f.min()) >= 0.3 and float(f.max()) <= 1.2
    kp = jax.vmap(lambda kk: g1dr.sample_kp_scale(kk, (0.8, 1.2), 29))(ks)
    assert kp.shape == (200, 29) and float(kp.min()) >= 0.8 and float(kp.max()) <= 1.2
    p = jax.vmap(lambda kk: g1dr.sample_push(kk, 1.0, 0.6))(ks)
    assert float(jnp.max(jnp.linalg.norm(p[:, :2], axis=1))) <= 1.0 + 1e-6 and float(jnp.max(jnp.abs(p[:, 2]))) <= 0.6
    d = jax.vmap(lambda kk: g1dr.sample_delay(kk, 0.5))(ks)
    assert set(np.unique(np.asarray(d)).tolist()) <= {0.0, 1.0} and 0.3 < float(d.mean()) < 0.7
    ep = g1dr.sample_episode(k, g1dr.G1DR(), 29)
    assert float(ep.friction) == 1.0 and float(ep.delay) == 0.0 and np.all(np.asarray(ep.kp) == 1.0)


def test_gait_clock():
    cmd = jnp.array([0.5, 0.0, 0.0])
    T, beta = gait.schedule(cmd, jnp.ones(3))
    cad, lift, dbl = gait.targets(cmd, jnp.ones(3))
    assert float(T) == pytest.approx(2.0 / float(cad)) and float(beta) == pytest.approx(0.5 * (1 + float(dbl)))
    assert 1.3 <= float(cad) <= 2.6 and 0.025 <= float(lift) <= 0.15
    ph = jnp.linspace(0, 1, 101)
    st = jax.vmap(lambda p: gait.stance(p, beta))(ph)
    assert float(jnp.min(st.sum(1))) > 0.5  # at least one foot in stance (beta > 0.5)
    pr = jax.vmap(lambda p: gait.swing_progress(p, beta))(ph)
    assert float(pr.min()) >= 0.0 and float(pr.max()) <= 1.0


@pytest.fixture(scope="module")
def env():
    from nablapo.tasks.joystick.env import JoystickEnv
    rw = JoystickReward(**{f.name: 1.0 for f in dataclasses.fields(JoystickReward)})
    dr = g1dr.G1DR(**{n: "on" for n in GENERIC})
    return JoystickEnv(dataclasses.replace(JoystickConfig(), reward=rw, dr=dr), SCENE)


@needs_g1
def test_interface(env):
    e = env.bind(env.tables())
    n = 3
    s = jax.vmap(e.reset)(jax.random.split(jax.random.PRNGKey(0), n), jnp.zeros(n, jnp.int32))
    h, g = jax.vmap(e.policy_obs)(s, jax.random.split(jax.random.PRNGKey(1), n))
    assert h.shape == (n, env.obs.hist_dim) and g.shape == (n, env.obs.goal_dim)
    assert jax.vmap(e.critic_obs)(s).shape == (n, env.obs.critic_dim)
    assert jax.vmap(e.hazard_features)(s).shape == (n, 2 * len(env.hazard_thresholds))
    s2 = jax.vmap(e.restore)(env.compact(s))
    np.testing.assert_allclose(s2.dx.xpos, s.dx.xpos, atol=1e-6)
    a = 0.1 * jnp.ones((n, env.action_dim))
    s3 = jax.vmap(e.finish_physics)(s, a, s.dx.qpos, s.dx.qvel, s.dx.qacc_warmstart)
    assert np.all(np.asarray(s3.ep) == 1) and np.allclose(s3.prev_a, a)
    r, terms = jax.vmap(e.reward)(s, s3, a)
    assert set(terms) == {f.name for f in dataclasses.fields(JoystickReward)} and np.all(np.isfinite(r))
    assert not np.any(jax.vmap(e.terminated)(s))
    assert np.all(np.isfinite(np.asarray(jax.vmap(e.mirror_weight)(s))))


@needs_g1
def test_fixed_commands(env):
    from nablapo.tasks.joystick.env import JoystickEnv
    cmds = np.array([[0.5, 0.0, 0.0], [0.0, 0.0, -0.8]], np.float32)
    ev = JoystickEnv(env.cfg, SCENE, eval_cmds=cmds)
    e = ev.bind(ev.tables())
    s = jax.vmap(e.reset)(jax.random.split(jax.random.PRNGKey(0), 2), jnp.arange(2, dtype=jnp.int32))
    np.testing.assert_allclose(s.xi.cmd, cmds)
    s2 = jax.vmap(e.finish_physics)(s, jnp.zeros((2, ev.nu)), s.dx.qpos, s.dx.qvel, s.dx.qacc_warmstart)
    np.testing.assert_allclose(s2.xi.cmd, cmds)


@needs_g1
def test_push_increment_matches_kinematics(env):
    """The push's rigid cvel increment equals the velocities MJX recomputes from the pushed qvel."""
    e = env.bind(env.tables())
    s = e.reset(jax.random.PRNGKey(3), jnp.int32(0))
    s = s._replace(dx=s.dx.replace(qvel=s.dx.qvel.at[:6].set(jnp.array([0.2, -0.1, 0.05, 0.1, 0.2, -0.3]))))
    s = s._replace(dx=e._post(e.model_for(s.xi), s.dx))
    xi = s.xi._replace(timers=s.xi.timers.at[1].set(1.0))  # the push fires
    dx2, _ = e._push(s.dx, xi, jax.random.PRNGKey(4))
    assert float(jnp.abs(dx2.qvel - s.dx.qvel).max()) > 1e-3
    ref = e._post(e.model_for(s.xi), dx2)
    np.testing.assert_allclose(dx2.cvel, ref.cvel, atol=1e-4)


@needs_g1
def test_mirror(env):
    mir = env.mirror()
    k = jax.random.PRNGKey(5)
    h = jax.random.normal(k, (4, env.obs.hist_dim))
    g = jax.random.normal(jax.random.fold_in(k, 1), (4, env.obs.goal_dim))
    a = jax.random.normal(jax.random.fold_in(k, 2), (4, env.action_dim))
    np.testing.assert_allclose(mir.hist(mir.hist(h)), h, atol=1e-6)
    np.testing.assert_allclose(mir.goal(mir.goal(g)), g, atol=1e-6)
    np.testing.assert_allclose(mir.action(mir.action(a)), a, atol=1e-6)
    np.testing.assert_allclose(mir.joints(env.q0), env.q0, atol=1e-6)
    ctx = jax.random.normal(k, (2, env.wm_ctx_dim))
    np.testing.assert_allclose(env.wm_mirror_ctx(env.wm_mirror_ctx(ctx)), ctx, atol=1e-6)


def test_arm_ramp():
    T = registry.get("joystick")
    cfg = JoystickConfig()
    t = T(dataclasses.replace(cfg, terms=dataclasses.replace(cfg.terms, arm_ramp=(2000, 6000))))
    assert t.ramp(0) == 0.0 and t.ramp(4000) == 0.5 and t.ramp(7000) == 1.0
    upd, rec = t.on_update(4000, {}, None)
    assert float(upd["arm_ramp"]) == 0.5 and rec == {"arm_ramp": 0.5}
    assert t.on_update(4000, {}, None) == ({}, {})
    assert T(cfg).ramp(10) == 1.0


def test_mirror_loss_zero_for_equivariant_policy():
    """The regression's mirror term vanishes for a policy with pi(o) = M pi(M o) and is positive otherwise."""
    import optax

    from nablapo.core import targets
    from nablapo.core.config import TargetConfig

    class Mir:
        hist = staticmethod(lambda h: -h)
        goal = staticmethod(lambda g: -g)
        action = staticmethod(lambda a: -a)

    H, n = 2, 4
    odd = lambda p, h, g: p["w"] * jnp.concatenate([h, g], -1)  # noqa: E731 - equivariant under the negation
    even = lambda p, h, g: p["w"] * jnp.abs(jnp.concatenate([h, g], -1))  # noqa: E731 - not equivariant
    outs = {"a_pi": jnp.zeros((H, n, 2)), "hist": jnp.ones((H, n, 1)), "goal": jnp.ones((H, n, 1)),
            "symw": jnp.ones((H, n))}
    opt = optax.sgd(0.0)
    actor = {"w": jnp.ones(())}

    def loss(apply, sym):
        cfg = TargetConfig(enabled=True, steps=1, batch=8, mirror_loss=sym, lr=0.0)
        buf = targets.init_buffer(cfg, H, n, 1, 1, 2, opt.init(actor))
        assert ("symw" in buf) == (sym > 0)
        up = targets.make_update(cfg, H, n, 0.0, 0, jnp.ones(2), apply, opt, mirror=Mir() if sym > 0 else None)
        return float(up(actor, buf, -jnp.ones((H, n, 2)), outs, jax.random.PRNGKey(0))[2])

    assert loss(odd, 1.0) == pytest.approx(loss(odd, 0.0))
    assert loss(even, 1.0) > loss(even, 0.0) + 1.0
