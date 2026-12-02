"""The terrain family: the basic generator, the hooks, and task-interface conformance of the TerrainEnv on CPU (heights
from the source's JAX surface; needs the Menagerie G1 for the env tests)."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nablapo.core.tree import select
from nablapo.data import menagerie_dir
from nablapo.tasks import registry
from nablapo.tasks.terrain import evaluate as _evaluate  # noqa: F401 (registers the scenarios)
from nablapo.tasks.terrain import hooks
from nablapo.tasks.terrain.config import TerrainConfig, TerrainReward
from nablapo.tasks.terrain.generator import BasicGenerator, GeneratorConfig
from nablapo.tasks.terrain.sensors import with_grad
from nablapo.tasks.terrain.source import heights_jax

SCENE = menagerie_dir() / "unitree_g1" / "scene_mjx.xml"
needs_g1 = pytest.mark.skipif(not SCENE.exists(), reason="no Menagerie G1 ($MENAGERIE_DIR)")


def test_registered():
    assert "terrain" in registry.names()
    assert registry.get("terrain").Config().family == "terrain"


def test_generator_stairs():
    g = BasicGenerator(GeneratorConfig(types=("flat", "stairs"), levels=3))
    geom = g.geometry()
    assert g.params.shape == (2, 3) and g.params[1, -1] == pytest.approx(0.23) and g.params[1, 0] == pytest.approx(0.05)
    o, p, t = g.origin[1, 2], g.params[1, 2], 0.30
    x = o[0] + np.array([1.0, 2.0 + 0.5 * t, 2.0 + 1.5 * t, 4.0, 6.0 - 0.5 * t, 7.0])
    z = geom.height_np(x, np.full(6, o[1]))
    np.testing.assert_allclose(z, [0.0, p, 2 * p, 5 * p, p, 0.0], atol=1e-9)
    stair = geom.boxes[(geom.box_tile[:, 0] == 1) & (geom.box_tile[:, 1] == 2)][1:]
    np.testing.assert_allclose(stair[:, 2] - stair[:, 14], -0.05)  # nested: every stair box starts 5 cm below ground
    assert g.nursery[1] < 0 and len(geom.hf_head) == 0


def test_heights_jax_matches_numpy():
    g = BasicGenerator(GeneratorConfig(levels=3, seed=3))
    geom = g.geometry()
    rng = np.random.default_rng(0)
    xy = np.stack([rng.uniform(0, 24, 4000), rng.uniform(-2, 10, 4000)], -1)
    z, slope = heights_jax(geom, jnp.asarray(xy, jnp.float32))
    np.testing.assert_allclose(np.asarray(z), geom.height_np(xy[:, 0], xy[:, 1], floor=-4.0), atol=2e-5)
    assert len(geom.hf_head) == 3 and float(jnp.max(jnp.abs(slope))) > 0


def test_grad_rules():
    pts = jnp.ones((5, 2))
    slope = jnp.arange(10.0).reshape(5, 2)
    g = jax.grad(lambda p: jnp.sum(with_grad(jnp.zeros(5), slope, p, "first_order")))(pts)
    np.testing.assert_allclose(g, slope)
    g = jax.grad(lambda p: jnp.sum(with_grad(jnp.zeros(5), slope, p, "none")))(pts)
    np.testing.assert_allclose(g, 0.0)


def test_registries():
    with pytest.raises(ValueError):
        hooks.register_command("lane", hooks.LaneCommand)
    with pytest.raises(KeyError):
        hooks.source("no_such_source")


def _cfg(**kw):
    return TerrainConfig(levels=3, heights="source", pool_size=16, settle_steps=0, **kw)


def _env(cfg):
    from nablapo.tasks.terrain.task import TerrainTask
    return TerrainTask(cfg).make_env()


@pytest.fixture(scope="module")
def env():
    return _env(_cfg(dr=dataclasses.replace(TerrainConfig().dr, friction="on", obs_noise="on")))


@needs_g1
def test_interface(env):
    e = env.bind(env.tables())
    n = 6
    s = e.batch_reset(jax.random.PRNGKey(0), n)
    h, g = e.policy_obs(s, jax.random.split(jax.random.PRNGKey(1), n))
    assert h.shape == (n, env.obs.hist_dim) and g.shape == (n, env.obs.goal_dim) and env.obs.goal_dim == 4 + 144
    assert e.critic_obs(s).shape == (n, env.obs.critic_dim)
    assert np.all(np.isfinite(np.asarray(g)))
    r, terms = e.reward(s, s, jnp.zeros((n, env.action_dim)))
    assert set(terms) == {f.name for f in dataclasses.fields(TerrainReward)} and np.all(np.isfinite(r))
    assert not np.any(e.terminated(s)) and not np.any(e.truncated(s))
    # standing on the start pad: the scan around the base reads the ground at z = 0
    np.testing.assert_allclose(e.ground(s), 0.0, atol=1e-6)
    s2 = e.restore(e.compact(s))
    np.testing.assert_allclose(s2.xpos, s.xpos, atol=1e-5)
    for a, b in zip(jax.tree_util.tree_leaves(s2.xi), jax.tree_util.tree_leaves(s.xi)):
        np.testing.assert_allclose(a, b, atol=1e-6)
    assert env.time_limit == int(np.ceil(1.3 * (env.source.finish_x - env.source.spawn_x) / 0.5 / 0.02))


@needs_g1
def test_reset_select_replaces_every_leaf(env):
    """The learner's reset select (core.tree.select without a skip mask, as for tasks that reset themselves) replaces
    every leaf of the state, xi included."""
    e = env.bind(env.tables())
    a = e.batch_reset(jax.random.PRNGKey(0), 4)
    b = e.batch_reset(jax.random.PRNGKey(5), 4)
    b = b._replace(ep=b.ep + 7, xi={**b.xi, "clock": {**b.xi["clock"], "phase": b.xi["clock"]["phase"] + 0.25}})
    out = select(jnp.ones(4, bool), a, b)
    for x, y in zip(jax.tree_util.tree_leaves(out), jax.tree_util.tree_leaves(a)):
        np.testing.assert_array_equal(x, y)


@needs_g1
def test_zero_weight_term_is_absent():
    hooks._TERMS.pop("test_dummy", None)
    hooks.register_term("test_dummy", lambda env, prev, s, a: jnp.ones(s.ep.shape), weight=0.0)
    e0 = _env(_cfg())
    e1 = _env(_cfg(extra_terms=("test_dummy",)))
    e2 = _env(_cfg(extra_terms=("test_dummy:0.5",)))
    s = e0.bind(e0.tables()).batch_reset(jax.random.PRNGKey(0), 3)
    a = jnp.zeros((3, e0.action_dim))
    r0, t0 = e0.bind(e0.tables()).reward(s, s, a)
    r1, t1 = e1.bind(e1.tables()).reward(s, s, a)
    r2, t2 = e2.bind(e2.tables()).reward(s, s, a)
    np.testing.assert_array_equal(r0, r1)
    assert set(t0) == set(t1) and "test_dummy" in t2
    np.testing.assert_allclose(t2["test_dummy"], 0.02 * 0.5)
    hooks._TERMS.pop("test_dummy")


@needs_g1
def test_levels_and_holdout():
    env = _env(_cfg(holdout_types=("rough",), holdout_levels=("stairs:2",)))
    sched = env.level_schedule
    typ, lev = sched.sample(env, jax.random.PRNGKey(0), 4000, env.levels)
    typ, lev = np.asarray(typ), np.asarray(lev)
    assert set(typ) == {0, 2} and lev[typ == 2].max() == 1 and lev[typ == 0].max() == 2
    assert sched.update(env.levels, {}) is env.levels


@needs_g1
def test_wm_replace_keeps_values(env):
    e = env.bind(env.tables())
    s = e.batch_reset(jax.random.PRNGKey(2), 3)
    s2 = e.wm_replace(s, e.wm_vec(s))
    for x, y in zip(jax.tree_util.tree_leaves(s2), jax.tree_util.tree_leaves(s)):
        np.testing.assert_allclose(x, y, atol=1e-5)
    assert e.wm_ctx(s).shape == (3, env.wm_ctx_dim)
    np.testing.assert_allclose(e.survival(s), 1.0, atol=1e-3)


def test_tile_metrics():
    from nablapo.tasks.terrain.evaluate import tile_metrics

    class E:
        types, ntype, nlevel, components = ("flat", "stairs"), 2, 2, ()
        level_schedule = None

        class source:
            spawn_x, finish_x = 0.9, 6.4
    k = np.arange(8) % 4
    out = dict(type=k // 2, level=k % 2, crossed=np.array([1, 1, 1, 0, 1, 1, 1, 0], bool),
               fell=np.array([0, 0, 0, 1, 0, 0, 0, 0], bool), progress=np.full(8, 6.4), ret=np.ones(8), steps=np.ones(8))
    rec = tile_metrics(E, out)
    assert rec["success_by_level"] == {"flat": [1.0, 1.0], "stairs": [1.0, 0.0]}
    assert rec["falls_by_level"]["stairs"] == [0.0, 0.5] and rec["level"] == {"flat": 1, "stairs": 0}
    assert rec["success"] == 0.75 and rec["progress"] == 1.0


@needs_g1
def test_mirror_twice_is_identity(env):
    mir = env.mirror()
    rng = np.random.default_rng(0)
    for f, d in ((mir.hist, env.obs.hist_dim), (mir.goal, env.obs.goal_dim), (mir.critic, env.obs.critic_dim),
                 (mir.action, env.action_dim)):
        x = jnp.asarray(rng.normal(size=(5, d)), jnp.float32)
        y = f(x)
        assert not np.allclose(y, x)
        np.testing.assert_array_equal(f(y), x)
    perm, sign = env.wm_mirror()
    assert sorted(perm) == list(range(env.nu)) and np.all(perm[perm] == np.arange(env.nu))
    c = jnp.asarray(rng.normal(size=(3, env.wm_ctx_dim)), jnp.float32)
    np.testing.assert_array_equal(env.wm_mirror_ctx(env.wm_mirror_ctx(c)), c)


@needs_g1
def test_mirror_of_a_mirrored_state():
    """Mirroring the world (y -> -y about the lane centre) of a reset state on lanes symmetric in y gives the mirrored
    observations: scan, proprioception."""
    env = _env(_cfg(types=("flat", "stairs")))
    e = env.bind(env.tables())
    s = e.batch_reset(jax.random.PRNGKey(4), 3)
    q, v = s.qpos, s.qvel
    perm, sign = env.perm, env.sign
    yc = s.xi["tile"]["org"][:, 1]
    qm = q.at[:, 1].set(2 * yc - q[:, 1]).at[:, 4].multiply(-1).at[:, 6].multiply(-1)
    qm = qm.at[:, 7:].set(env.q0 + (q[:, 7:] - env.q0)[:, perm] * sign)
    vm = v.at[:, 1].multiply(-1).at[:, 3].multiply(-1).at[:, 5].multiply(-1).at[:, 6:].set(v[:, 6:][:, perm] * sign)
    sm = e.sense(s._replace(qpos=qm, qvel=vm, xpos=e.kin(qm)))
    mir = env.mirror()
    np.testing.assert_allclose(env.scan.obs(e, sm), env.scan.mirror(e, "height_scan", env.scan.obs(e, s)), atol=1e-5)
    p = e.proprio(q, v, s.xi, s.prev_a)
    pm = e.proprio(qm, vm, sm.xi, s.prev_a)
    np.testing.assert_allclose(pm, mir.proprio(p), atol=1e-5)


def test_clock_period_gate_events():
    from nablapo.tasks.terrain.hooks import GaitClock
    ck = GaitClock(TerrainConfig(gait_period_table=(0.5, 0.8, 1.0, 0.6), clock_gate_steps=3,
                                 clock_reset_on_command=True))

    class E:
        dt = 0.02

        class command:
            @staticmethod
            def command(env, s):
                return s.c

    from types import SimpleNamespace as NS
    mk = lambda c, ph, cmd0, since: NS(c=jnp.asarray(c), ep=jnp.zeros(len(c)),  # noqa: E731
                                       xi={"clock": {"phase": jnp.asarray(ph), "cmd": jnp.asarray(cmd0),
                                                     "since": jnp.asarray(since)}})
    s = mk([[0.5, 0, 0], [0.75, 0, 0], [2.0, 0, 0]], [0.1, 0.1, 0.1], [[0.5, 0, 0], [0.75, 0, 0], [2.0, 0, 0]], [5, 0, 0])
    np.testing.assert_allclose(ck.period(E, s), [0.8, 0.7, 0.6], rtol=1e-6)
    s2 = mk([[0.5, 0, 0], [1.0, 0, 0], [2.0, 0, 0]], [0.1, 0.1, 0.1], [[0.5, 0, 0], [0.75, 0, 0], [2.0, 0, 0]], [5, 0, 0])
    u = ck.update(E, s, s2)
    np.testing.assert_allclose(u["phase"], [0.1 + 0.02 / 0.8, 0.0, 0.1 + 0.02 / 0.6], rtol=1e-6)
    np.testing.assert_array_equal(u["since"], [6, 0, 1])
    g = ck.gate(E, mk([[0.5, 0, 0]] * 2, [0.0, 0.0], [[0.5, 0, 0]] * 2, [2, 3]))
    np.testing.assert_array_equal(g, [0.0, 1.0])


@needs_g1
def test_start_rows_and_component_start(tmp_path):
    e0 = _env(_cfg())
    b0 = e0.bind(e0.tables())
    s = b0.batch_reset(jax.random.PRNGKey(9), 5)
    s = s._replace(qpos=s.qpos.at[:, 2].add(0.05))
    np.savez(tmp_path / "rows.npz", **b0.start_rows(s))
    e1 = _env(_cfg(start_rows=str(tmp_path / "rows.npz"), start_rows_share=1.0))
    s1 = e1.bind(e1.tables()).batch_reset(jax.random.PRNGKey(1), 40)
    hit = np.isclose(np.asarray(s1.qpos)[:, None, 2], np.asarray(s.qpos)[None, :, 2], atol=1e-6).any(1)
    assert hit.all()

    class Lift(hooks.Component):
        name = "test_lift"

        def start(self, env, key, state):
            return {"qpos": state.qpos.at[:, 2].add(0.3)}
    hooks._COMPONENTS.pop("test_lift", None)
    hooks.register_component("test_lift", lambda cfg: Lift())
    e2 = _env(_cfg(components=("test_lift",)))
    s2 = e2.bind(e2.tables()).batch_reset(jax.random.PRNGKey(0), 4)
    s0 = e0.bind(e0.tables()).batch_reset(jax.random.PRNGKey(0), 4)
    np.testing.assert_allclose(s2.qpos[:, 2], s0.qpos[:, 2] + 0.3, atol=1e-6)
    np.testing.assert_allclose(s2.xpos[:, 1:, 2], s0.xpos[:, 1:, 2] + 0.3, atol=1e-5)
    hooks._COMPONENTS.pop("test_lift")


@needs_g1
def test_aux_tables_reach_the_env():
    from nablapo.core import aux
    aux._AUX.pop("test_aux", None)
    aux.register_aux("test_aux", lambda key, env: {"w": jnp.ones(3)}, lambda st, batch, key: st)
    assert "test_aux" in aux.names() and aux.get("test_aux").name == "test_aux"
    env = _env(_cfg())
    e = env.bind({**env.tables(), "aux/test_aux": {"w": jnp.full(3, 2.0)}})
    assert float(e.aux["test_aux"]["w"][0]) == 2.0 and "aux/test_aux" not in e.bound
    rec = e.aux_record(e.batch_reset(jax.random.PRNGKey(0), 2))
    assert rec["qpos"].shape == (2, env.m.nq)
    aux._AUX.pop("test_aux")


def test_scenario_metrics():
    from nablapo.tasks.terrain.evaluate import scenario_metrics
    T, n = 100, 4
    qpos = np.zeros((T, n, 36))
    qpos[..., 3] = 1.0
    qvel = np.zeros((T, n, 35))
    qvel[..., 0] = 0.5
    out = dict(case=np.array([0, 0, 1, 1]), fell=np.array([0, 1, 0, 0], bool), qpos=qpos, qvel=qvel,
               alive=np.ones((T, n), bool))
    sc = hooks.scenario("flat_steady")
    cases = (("a", "flat", 0, ((100, (0.5, 0.0, 0.0)),)), ("b", "flat", 0, ((100, (1.0, 0.0, 0.0)),)))
    rec = scenario_metrics(None, sc, cases, None, out)
    assert rec["cases"]["a"]["falls"] == 0.5 and rec["cases"]["a"]["segments"][0]["speed_err"] == 0.0
    assert rec["cases"]["b"]["segments"][0]["speed_err"] == 0.5


def test_clock_gate_trigger_override():
    from types import SimpleNamespace as NS

    from nablapo.tasks.terrain.hooks import GaitClock

    class StartTrigger(GaitClock):
        def gate_trigger(self, prev_cmd, cmd):
            return (jnp.linalg.norm(prev_cmd[:, :2], axis=-1) <= 0.05) & (jnp.linalg.norm(cmd[:, :2], axis=-1) > 0.05)

    class E:
        dt = 0.02

        class command:
            @staticmethod
            def command(env, s):
                return s.c
    c0 = jnp.asarray([[0.0, 0, 0], [0.5, 0, 0], [0.5, 0, 0]])
    c1 = jnp.asarray([[0.6, 0, 0], [0.6, 0, 0], [0.5, 0, 0]])
    s0 = NS(c=c0, ep=jnp.zeros(3), xi={"clock": {"phase": jnp.zeros(3), "cmd": c0, "since": jnp.full(3, 9)}})
    s1 = NS(c=c1, ep=jnp.zeros(3), xi=s0.xi)
    cfg = TerrainConfig(clock_gate_steps=3)
    np.testing.assert_array_equal(GaitClock(cfg).update(E, s0, s1)["since"], [0, 0, 10])
    np.testing.assert_array_equal(StartTrigger(cfg).update(E, s0, s1)["since"], [0, 10, 10])
