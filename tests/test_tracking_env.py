"""Task-interface conformance of the tracking task on a small synthetic library (CPU; needs the Menagerie G1)."""

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

from nablapo.data import menagerie_dir
from nablapo.tasks import registry

SCENE = menagerie_dir() / "unitree_g1" / "scene_mjx.xml"
pytestmark = pytest.mark.skipif(not SCENE.exists(), reason="no Menagerie G1 ($MENAGERIE_DIR)")


@pytest.fixture(scope="module")
def env():
    from nablapo.tasks.tracking import motion
    from nablapo.tasks.tracking.config import TrackingConfig, TrackingDR
    from nablapo.tasks.tracking.env import BODIES, TrackingEnv
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    n = 40
    raw = np.zeros((n, 7 + 29))
    raw[:, 2] = 0.79 + 0.01 * np.sin(np.arange(n) / 5)
    raw[:, 6] = 1.0  # quaternion (x, y, z, w) = identity
    parts = [motion.process_clip(m, raw, BODIES) for _ in range(2)]
    cat = lambda i: np.concatenate([p[i] for p in parts]).astype(np.float32)  # noqa: E731
    L = len(parts[0][0])
    lib = motion.MotionLibrary(cat(0), cat(1), cat(2), cat(3), cat(4), cat(5),
                               np.concatenate([np.full(L, L - 1), np.full(L, 2 * L - 1)]), ["a", "b"],
                               np.array([0, L]), 50.0, BODIES, {})
    cfg = TrackingConfig(anchor_to_decoder=True, residual_action=True, dr=TrackingDR(friction="on", obs_noise="on"))
    e = TrackingEnv(lib, cfg, SCENE)
    e.lib, e.body_names = lib, BODIES
    return e


def test_registered():
    assert "tracking" in registry.names()
    assert registry.get("tracking").Config().family == "tracking"


def test_interface(env):
    tables = env.tables()
    e = env.bind(tables)
    s = jax.vmap(e.reset)(jax.random.split(jax.random.PRNGKey(0), 3), jnp.array([0, 5, 30]))
    h, g = jax.vmap(e.policy_obs)(s, jax.random.split(jax.random.PRNGKey(1), 3))
    assert h.shape == (3, env.obs.hist_dim) and g.shape == (3, env.obs.goal_dim)
    assert jax.vmap(e.critic_obs)(s).shape == (3, env.obs.critic_dim)
    assert env.obs.decoder_tail == 6
    assert jax.vmap(e.hazard_features)(s).shape == (3, 2 * len(env.hazard_thresholds))
    s2 = jax.vmap(e.restore)(env.compact(s))
    np.testing.assert_allclose(s2.dx.xpos, s.dx.xpos, atol=1e-6)
    r, terms = jax.vmap(e.reward)(s, s, jnp.zeros((3, env.action_dim)))
    assert set(terms) >= {"body_pos", "action_rate"} and np.all(np.isfinite(r))
    assert not np.any(jax.vmap(e.terminated)(s))
    zs = e.static_goals(jnp.array([0, 5, 30]), 4)
    assert zs.shape == (4, 3, env.obs.goal_dim - env.obs.decoder_tail)
    assert float(env.max_reward) == pytest.approx(0.02 * 5.0)


def test_compact_matches_full(env):
    """task.library = compact on the same library: observations, static goals and reward terms equal the full tables'
    to float32 rounding (MJX reference kinematics on the CPU)."""
    import dataclasses

    from nablapo.core.windows import batched
    from nablapo.tasks.tracking.env import CompactTrackingEnv

    lib = type("Lib", (), {})()
    lib.qpos, lib.qvel, lib.last = np.asarray(env.ref_qpos), np.asarray(env.ref_qvel), np.asarray(env.ref_last)
    lib.names, lib.starts, lib.bodies = env.lib_names, env.starts, env.body_names
    for vp in ("com", "origin"):
        full = env if vp == env.cfg.ref_vel_point else type(env)(env.lib, dataclasses.replace(env.cfg, ref_vel_point=vp),
                                                                 SCENE)
        comp = CompactTrackingEnv(lib, dataclasses.replace(full.cfg, library="compact"), SCENE)
        assert comp.batched and set(comp.tables()) == {"ref_qpos", "ref_qvel", "ref_last"}
        F, C = batched(full, full.tables()), batched(comp, comp.tables())
        fr = jnp.array([0, 5, 30, 41])
        keys = jax.random.split(jax.random.PRNGKey(0), 4)
        s, sc = F["reset"](keys, fr), C["reset"](keys, fr)
        ok = jax.random.split(jax.random.PRNGKey(1), 4)
        for a, b in zip(F["policy_obs"](s, ok), C["policy_obs"](sc, ok)):
            np.testing.assert_allclose(a, b, atol=2e-5)
        np.testing.assert_allclose(F["critic_obs"](s), C["critic_obs"](sc), atol=2e-5)
        a = 0.1 * jnp.ones((4, full.action_dim))
        _, tf = F["reward"](s, s, a)
        _, tc = C["reward"](sc, sc, a)
        for k in tf:
            np.testing.assert_allclose(tf[k], tc[k], atol=1e-6)
        np.testing.assert_allclose(full.static_goals(fr, 4), comp.bind(comp.tables()).static_goals(fr, 4), atol=2e-5)
