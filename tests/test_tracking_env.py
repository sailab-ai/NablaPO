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
    return TrackingEnv(lib, cfg, SCENE)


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
