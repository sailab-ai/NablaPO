"""The joint task: its config onto the two families' configs, and the JointEnv on CPU over a small synthetic library
(needs the Menagerie G1 for the env tests): the per-episode family selection of reset, step, reward and termination,
the joint goal and critic layouts, replay rows, the mirror and the families' views of the evaluators."""

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

from nablapo.config import load_config
from nablapo.data import menagerie_dir
from nablapo.tasks import registry
from nablapo.tasks.g1 import dr as g1dr
from nablapo.tasks.joint.config import JointConfig, joystick_config, tracking_config

ROOT = Path(__file__).resolve().parents[1]
SCENE = menagerie_dir() / "unitree_g1" / "scene_mjx.xml"
needs_g1 = pytest.mark.skipif(not SCENE.exists(), reason="no Menagerie G1 ($MENAGERIE_DIR)")


def test_registered():
    assert "joint" in registry.names()
    T = registry.get("joint")
    assert T.Config().family == "joint" and T.actor_family == "enc_dec"
    names = [t.name for t in T.reward_terms]
    assert "tracking/body_pos" in names and "joystick/v_lin" in names and len(names) == len(set(names))
    assert tuple(t.name for t in T.dr_terms) == g1dr.DR_NAMES


def test_family_configs():
    cfg = load_config(ROOT / "configs" / "demos" / "joint_joystick_lafan1.toml", extensions=False).task
    tc, jc = tracking_config(cfg), joystick_config(cfg)
    assert tc.residual_action and not tc.anchor_to_decoder and tc.engine == jc.engine == "forest"
    assert tc.term_height == jc.term_height and tc.term_tilt == jc.term_tilt
    assert tc.dr.friction == "on" and tc.dr.obs_noise == "on" and tc.dr.friction_range == cfg.dr.friction_range
    assert jc.dr == cfg.dr and jc.qvel_limit == 100.0 and jc.reward.v_lin == 1.5
    joy = load_config(ROOT / "configs" / "demos" / "joystick_early.toml", extensions=False)
    joint = load_config(ROOT / "configs" / "demos" / "joint_joystick_lafan1.toml", extensions=False)
    assert jc.commands == joy.task.commands and jc.terms == joy.task.terms and jc.reward == joy.task.reward
    assert jc.dr == joy.task.dr
    # the joystick demo's learner with the muP / SiLU / LayerNorm networks and per-episode-type batch statistics
    jl, yl = joint.learner, joy.learner
    assert jl.optim.muon_rms == yl.optim.muon_rms == 0.0 and jl.optim.mup_scale and not yl.optim.mup_scale
    assert jl.actor.activation == "silu" and jl.window.group_stats and not yl.window.group_stats
    assert jl.targets == yl.targets and jl.schedule == yl.schedule and jl.num_envs == yl.num_envs
    assert joint.learner.window.term_penalty_offsets == (0.08, 0.10)


@pytest.fixture(scope="module")
def envs():
    from nablapo.tasks.joint.env import JointEnv
    from nablapo.tasks.joystick.config import JoystickReward
    from nablapo.tasks.joystick.env import JoystickEnv
    from nablapo.tasks.tracking import motion
    from nablapo.tasks.tracking.env import BODIES, TrackingEnv
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    n = 40
    raw = np.zeros((n, 7 + 29))
    raw[:, 2] = 0.79 + 0.01 * np.sin(np.arange(n) / 5)
    raw[:, 6] = 1.0
    parts = [motion.process_clip(m, raw, BODIES) for _ in range(2)]
    cat = lambda i: np.concatenate([p[i] for p in parts]).astype(np.float32)  # noqa: E731
    L = len(parts[0][0])
    lib = motion.MotionLibrary(cat(0), cat(1), cat(2), cat(3), cat(4), cat(5),
                               np.concatenate([np.full(L, L - 1), np.full(L, 2 * L - 1)]), ["a", "b"],
                               np.array([0, L]), 50.0, BODIES, {})
    rw = JoystickReward(**{f.name: 1.0 for f in dataclasses.fields(JoystickReward)})
    dr = g1dr.G1DR(**{nm: "on" for nm in g1dr.DR_NAMES})
    cfg = JointConfig(joystick_share=0.5, dr=dr)
    cfg = dataclasses.replace(cfg, tracking=dataclasses.replace(cfg.tracking, residual_action=True),
                              joystick=dataclasses.replace(cfg.joystick, reward=rw))
    tr = TrackingEnv(lib, tracking_config(cfg), SCENE)
    js = JoystickEnv(joystick_config(cfg), SCENE)
    return JointEnv(tr, js, 0.5, 16), tr, js


@needs_g1
def test_layout_and_space(envs):
    env, tr, js = envs
    assert env.obs.hist_dim == js.obs.hist_dim == tr.obs.hist_dim
    assert env.obs.goal_dim == tr.obs.goal_dim + js.obs.goal_dim + 1
    assert env.obs.critic_dim == tr.obs.critic_dim + js.obs.critic_dim + 1
    assert env.joy_index % 16 == 0 and env.joy_index >= tr.n_frames and env.n_space == env.joy_index + 1
    assert not env.valid[tr.n_frames:].any() and (env.valid[:tr.n_frames] == tr.valid).all()
    assert env.max_reward == max(tr.max_reward, js.max_reward)


@needs_g1
def test_episodes(envs):
    env, tr, js = envs
    e = env.bind(env.tables())
    n = 64
    s = jax.vmap(e.reset)(jax.random.split(jax.random.PRNGKey(0), n), jnp.full(n, 5, jnp.int32))
    j = np.asarray(s.mode) > 0
    assert 0 < j.sum() < n
    assert np.all(np.asarray(s.index)[j] == env.joy_index) and np.all(np.asarray(s.index)[~j] == 5)
    h, g = jax.vmap(e.policy_obs)(s, jax.random.split(jax.random.PRNGKey(1), n))
    g = np.asarray(g)
    gt, gj = tr.obs.goal_dim, js.obs.goal_dim
    assert h.shape == (n, env.obs.hist_dim) and g.shape == (n, env.obs.goal_dim)
    assert np.all(g[j, :gt] == 0) and np.all(g[~j, gt:gt + gj] == 0) and np.array_equal(g[:, -1], j * 1.0)
    c = np.asarray(jax.vmap(e.critic_obs)(s))
    assert c.shape == (n, env.obs.critic_dim) and np.all(c[j, :tr.obs.critic_dim] == 0)
    # a step: each env follows its own family's finish and reward
    a = 0.1 * jnp.ones((n, env.nu))
    s2 = jax.vmap(e.finish_physics)(s, a, s.dx.qpos, s.dx.qvel, s.dx.qacc_warmstart)
    assert np.all(np.asarray(s2.ep) == 1) and np.array_equal(np.asarray(s2.mode), np.asarray(s.mode))
    assert np.all(np.asarray(s2.index)[j] == env.joy_index) and np.all(np.asarray(s2.index)[~j] == 6)
    r, terms = jax.vmap(e.reward)(s, s2, a)
    rt, _ = jax.vmap(e.tr.reward)(jax.vmap(e._tr)(s), jax.vmap(e._tr)(s2), a)
    rj, _ = jax.vmap(e.js.reward)(jax.vmap(e._js)(s), jax.vmap(e._js)(s2), a)
    np.testing.assert_allclose(np.asarray(r), np.where(j, rj, rt), rtol=1e-6)
    assert all(np.all(np.asarray(v)[j] == 0) for k, v in terms.items() if k.startswith("tracking/"))
    assert all(np.all(np.asarray(v)[~j] == 0) for k, v in terms.items() if k.startswith("joystick/"))
    assert not np.any(jax.vmap(e.terminated)(s)) and not np.any(np.asarray(jax.vmap(e.truncated)(s))[j])
    assert jax.vmap(e.hazard_features)(s).shape == (n, 2 * len(env.hazard_thresholds))
    s3 = jax.vmap(e.restore)(env.compact(s2))
    np.testing.assert_allclose(s3.dx.xpos, s2.dx.xpos, atol=1e-5)
    np.testing.assert_array_equal(s3.mode, s2.mode)
    w = np.asarray(jax.vmap(e.mirror_weight)(s2))
    assert np.all(w[~j] == 0)


@needs_g1
def test_mirror(envs):
    env, tr, js = envs
    mir = env.mirror()
    k = jax.random.PRNGKey(5)
    g = jax.random.normal(k, (4, env.obs.goal_dim))
    np.testing.assert_allclose(mir.goal(mir.goal(g)), g, atol=1e-6)
    gt = tr.obs.goal_dim
    np.testing.assert_allclose(mir.goal(g)[:, gt:gt + 8], js.mirror().goal(g[:, gt:gt + 8]), atol=1e-6)
    h = jax.random.normal(k, (4, env.obs.hist_dim))
    np.testing.assert_allclose(mir.hist(h), js.mirror().hist(h), atol=1e-6)


@needs_g1
def test_family_views(envs):
    """The evaluators' family views give the joint env's goal of the same episode."""
    from nablapo.tasks.joint.env import FamilyView
    env, tr, js = envs
    e = env.bind(env.tables())
    n = 32
    s = jax.vmap(e.reset)(jax.random.split(jax.random.PRNGKey(2), n), jnp.full(n, 3, jnp.int32))
    j = np.asarray(s.mode) > 0
    _, g = jax.vmap(e.policy_obs)(s, jax.random.split(jax.random.PRNGKey(3), n))
    vt = FamilyView(e.tr, "tracking", js.obs.goal_dim).bind(e.tr.tables())
    vj = FamilyView(e.js, "joystick", tr.obs.goal_dim).bind(e.js.tables())
    _, gt = jax.vmap(vt.policy_obs)(jax.vmap(e._tr)(s), jax.vmap(lambda x: x)(jax.random.split(jax.random.PRNGKey(3), n)))
    _, gj = jax.vmap(vj.policy_obs)(jax.vmap(e._js)(s), jax.random.split(jax.random.PRNGKey(3), n))
    np.testing.assert_allclose(np.asarray(gt)[~j], np.asarray(g)[~j], atol=1e-6)
    np.testing.assert_allclose(np.asarray(gj)[j], np.asarray(g)[j], atol=1e-6)
    assert vt.lengths is tr.lengths and vt.max_reward == tr.max_reward


def test_group_stats():
    """Per-group batch statistics (learner.window.group_stats): the cotangent clip uses each group's median."""
    from nablapo.core.windows import clip_rows_to_median, group_median
    nrm = jnp.array([1.0, 2.0, 3.0, 10.0, 20.0, 0.0])
    live = nrm > 0
    grp = jnp.array([0, 0, 0, 1, 1, 1])
    np.testing.assert_allclose(group_median(nrm, live, grp, 2), [2.0, 2.0, 2.0, 15.0, 15.0, 15.0])
    np.testing.assert_allclose(group_median(nrm, live), np.full(6, 3.0))
    x = jnp.zeros((6, 1))
    g = jax.grad(lambda x_: jnp.sum(clip_rows_to_median(x_, 1.0, None, grp, 2) * nrm[:, None]))(x)
    np.testing.assert_allclose(g[:, 0], [1.0, 2.0, 2.0, 10.0, 15.0, 0.0])
    g = jax.grad(lambda x_: jnp.sum(clip_rows_to_median(x_, 1.0) * nrm[:, None]))(x)
    np.testing.assert_allclose(g[:, 0], [1.0, 2.0, 3.0, 3.0, 3.0, 0.0])
