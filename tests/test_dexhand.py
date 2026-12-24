"""The dexhand family on a small synthetic clip written to a temporary directory (CPU, no GPU and no dataset): the
data-directory lookup and the configs, and with NablaEngine (its conversion and kinematics) the clip loader, the scene
conversion, the task interface, start states and the episode-limit check."""

import dataclasses
import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from nablapo.tasks import registry

engine = pytest.mark.skipif(__import__("importlib").util.find_spec("nablaengine") is None, reason="no NablaEngine")

SCENE = """<mujoco model="hand_object">
  <compiler angle="radian"/>
  <default><geom contype="0" conaffinity="0"/><position kp="50" kv="2"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="palm" pos="0 0 0.15">
      <joint name="x" type="slide" axis="1 0 0" range="-1 1"/>
      <joint name="y" type="slide" axis="0 1 0" range="-1 1"/>
      <joint name="z" type="slide" axis="0 0 1" range="-1 1"/>
      <joint name="rx" type="hinge" axis="1 0 0" range="-3 3"/>
      <joint name="ry" type="hinge" axis="0 1 0" range="-3 3"/>
      <joint name="rz" type="hinge" axis="0 0 1" range="-3 3"/>
      <geom name="palm" type="box" size="0.04 0.04 0.01" mass="0.3"/>
      <site name="right_palm"/>
      <body name="thumb" pos="0.04 0.03 0">
        <joint name="thumb" type="hinge" axis="0 1 0" range="0 1.2"/>
        <geom name="thumb" type="capsule" fromto="0 0 0 0.05 0 0" size="0.008" mass="0.02"/>
        <site name="right_thumb_tip" pos="0.05 0 0"/>
      </body>
      <body name="index" pos="0.04 -0.03 0">
        <joint name="index" type="hinge" axis="0 1 0" range="0 1.2"/>
        <geom name="index" type="capsule" fromto="0 0 0 0.05 0 0" size="0.008" mass="0.02"/>
        <site name="right_index_tip" pos="0.05 0 0"/>
      </body>
    </body>
    <body name="right_object" pos="0.12 0 0.03">
      <freejoint/>
      <geom name="object" type="box" size="0.03 0.03 0.03" mass="0.1"/>
    </body>
    <body name="marker" mocap="true"><geom type="sphere" size="0.01"/></body>
  </worldbody>
  <contact>
    <pair geom1="object" geom2="floor"/>
    <pair geom1="thumb" geom2="object"/>
    <pair geom1="index" geom2="object"/>
  </contact>
  <actuator>
    <position joint="x"/><position joint="y"/><position joint="z"/>
    <position joint="rx"/><position joint="ry"/><position joint="rz"/>
    <position joint="thumb"/><position joint="index"/>
  </actuator>
</mujoco>
"""
N, REF_DT = 21, 0.04  # 0.8 s at 25 Hz: 41 frames at 50 Hz, then the held last pose


def write_clip(root):
    """A clip directory under root: the hand sinks 2 cm and closes its fingers; the object rests, then rises 4 cm."""
    task = root / "synthetic" / "lift"
    clip = task / "0"
    clip.mkdir(parents=True)
    (task / "scene.xml").write_text(SCENE)
    (task / "task_info.json").write_text(json.dumps({"ref_dt": REF_DT}))
    t = np.linspace(0.0, 1.0, N)
    q = np.zeros((N, 8 + 7))
    q[:, 2] = -0.02 * t
    q[:, 6] = q[:, 7] = 0.8 * t
    q[:, 6] -= 0.1 * (t == 0)  # the first frame's thumb below its range: starts are clipped to the ranges
    q[:, 8:11] = [0.12, 0.0, 0.03]
    q[:, 10] += 0.04 * np.clip(2 * t - 1, 0, 1)
    q[:, 11] = 1.0
    np.savez(clip / "trajectory_kinematic.npz", qpos=q)
    return "synthetic/lift/0"


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("dexhand")
    return root, write_clip(root)


@pytest.fixture(scope="module")
def env(data):
    from nablapo.tasks.dexhand.config import DexhandConfig
    from nablapo.tasks.dexhand.task import DexhandTask
    root, clip = data
    return DexhandTask(DexhandConfig(data_dir=str(root), clip=clip)).make_env()


def test_registered():
    assert "dexhand" in registry.names()
    assert registry.get("dexhand").Config().family == "dexhand"


def test_data_dir(data, monkeypatch):
    from nablapo.tasks.dexhand import reference
    root, clip = data
    monkeypatch.delenv("DEXHAND_DIR", raising=False)
    with pytest.raises(FileNotFoundError, match="DEXHAND_DIR"):
        reference.clip_dir("", clip)
    monkeypatch.setenv("DEXHAND_DIR", str(root))
    assert reference.clip_dir("", clip) == str(root / clip)
    with pytest.raises(FileNotFoundError, match="trajectory_kinematic.npz"):
        reference.clip_dir("", "synthetic/lift")
    with pytest.raises(ValueError, match="task.clip"):
        reference.clip_dir("", "")


@engine
def test_scene_and_reference(env):
    from nablapo.tasks.dexhand import scene
    rep = scene.check(env.scene)
    assert rep.ok(), rep.table()
    assert env.m.nq == env.mc.nq == env.nu + 7 == 15 and env.m.npair == 3 and env.mc.nmocap == 0
    assert len(env.sites) == 3  # the palm and the two fingertips the hand has
    q = env.ref.qpos
    assert env.n_frames == 41 + 25 and np.allclose(q[-25:], q[-1])
    assert np.allclose(np.linalg.norm(q[:, -4:], axis=-1), 1.0, atol=1e-6)
    assert q[20, 2] == pytest.approx(-0.01) and q[-1, 10] == pytest.approx(0.07)
    assert set(env.ref.source) == {"trajectory_kinematic.npz", "scene.xml", "task_info.json"}


@engine
def test_kinematics_match_mujoco(env):
    import mujoco
    q = env.ref.qpos[::7]
    a = env._derive(jnp.asarray(q, jnp.float32), jnp.zeros((len(q), env.mc.nv), jnp.float32))
    d = mujoco.MjData(env.mc)
    for i, row in enumerate(q):
        d.qpos[:] = row
        mujoco.mj_kinematics(env.mc, d)
        np.testing.assert_allclose(np.asarray(a["kp"][i]), d.site_xpos[env.sites], atol=2e-5)
        np.testing.assert_allclose(np.asarray(a["palm_R"][i]).ravel(), d.xmat[env.palm_body], atol=2e-5)


@engine
def test_interface(env):
    e = env.bind(env.tables())
    frames = jnp.arange(0, env.n_frames - 1, 9, dtype=jnp.int32)
    n = len(frames)
    s = e.reset_with(jax.random.split(jax.random.PRNGKey(0), n), frames, False)
    h, g = e.policy_obs(s)
    assert h.shape == (n, env.obs.hist_dim) and g.shape == (n, env.obs.goal_dim)
    assert env.obs.hist_dim == 3 * 8 + 3 * 2 + 6 + 3 + 6 + 3 + 3 and env.obs.goal_dim == 5 * (8 + 3 + 6)
    assert e.critic_obs(s).shape == (n, env.obs.critic_dim)
    assert e.hazard_features(s).shape == (n, 2 * len(env.hazard_thresholds))
    s2 = e.restore(env.compact(s))
    np.testing.assert_allclose(s2.aux["kp"], s.aux["kp"], atol=1e-6)
    r, terms = e.reward(s, s, jnp.zeros((n, env.nu)))
    assert set(terms) == {"keypoint", "finger", "palm_ori", "object_pos", "object_ori", "action_rate"}
    # on the reference: the maximum, except at frame 0, whose thumb the start clips into its range
    assert float(env.max_reward) == pytest.approx(0.02 * 5.0)
    np.testing.assert_allclose(np.asarray(r)[1:], env.max_reward, rtol=1e-4)
    assert float(r[0]) < float(r[1])
    assert not np.any(e.terminated(s)) and not np.any(e.truncated(s))
    # a step's bookkeeping without the engine: the reference's next state
    f2 = s.index + 1
    s3 = e._finish(s, f2, jnp.zeros((n, env.nu)), e.ref_qpos[f2], e.ref_qvel[f2], s.warm)
    assert s3.index.tolist() == f2.tolist() and s3.ep.tolist() == [1] * n and not np.any(s3.bad)
    # position targets: offsets about the next frame's pose, inside the joint ranges
    c = e.ctrl_of(jnp.ones((n, env.nu)), s.index)
    np.testing.assert_allclose(c[1, :3], e.ref_qpos[f2[1], :3] + 0.03, atol=1e-6)
    assert np.all(np.asarray(c) <= np.asarray(env.q_hi) + 1e-6)


@engine
def test_termination(env):
    e = env.bind(env.tables())
    s = e.reset_with(jax.random.split(jax.random.PRNGKey(0), 1), jnp.array([3], jnp.int32), False)
    for adr in (env.oq, 0):  # the object, then the palm, 0.2 m off the reference (0.15 m)
        q = s.qpos.at[:, adr].add(0.2)
        assert bool(e.terminated(e.restore({**env.compact(s), "qpos": q}))[0])
    assert bool(e.truncated(e.restore({**env.compact(s), "index": jnp.array([env.last], jnp.int32)}))[0])


@engine
def test_starts(env):
    e = env.bind(env.tables())
    n = 64
    s = e.reset_with(jax.random.split(jax.random.PRNGKey(1), n), jnp.zeros(n, jnp.int32), True)
    q0, lo, hi = (np.asarray(x) for x in (env.ref_qpos[0, :env.nu], env.q_lo, env.q_hi))
    q = np.asarray(s.qpos[:, :env.nu])
    assert np.all(q >= lo - 1e-6) and np.all(q <= hi + 1e-6)
    free = (q0 - lo > 0.1) & (hi - q0 > 0.1)  # joints whose noise the ranges do not cut
    assert free.sum() == 6 and 0.01 < (q - q0)[:, free].std() < 0.03
    dp = np.asarray(s.qpos[:, env.oq:env.oq + 2] - env.ref_qpos[0, env.oq:env.oq + 2])
    assert 0 < np.abs(dp).max() <= env.cfg.reset.object_noise + 1e-6
    assert np.all(np.asarray(s.qvel) == 0)
    # start frames: the default is the frames before the object leaves its rest pose
    p = env.ref.qpos[:, env.oq:env.oq + 3]
    assert env.valid[0] and not env.valid[env.last] and 1 < env.valid.sum() < env.n_frames // 2
    assert np.all(np.linalg.norm(p[env.valid] - p[0], axis=-1) <= env.cfg.reset.rest_tol)
    for frames, count in (("first", 1), ("all", env.n_frames - 1)):
        e1 = env.bind({})
        e1.cfg = dataclasses.replace(env.cfg, reset=dataclasses.replace(env.cfg.reset, frames=frames))
        assert e1._start_frames().sum() == count


def test_demo_config_resolves():
    from pathlib import Path

    from nablapo.config import resolve
    v = resolve(Path(__file__).resolve().parents[1] / "configs" / "demos" / "dexhand_apple.toml").values
    assert v["task.family"] == "dexhand" and v["task.reset.frames"] == "first" and v["task.reward.target_rate"] == 4.0
    # the family's defaults for core keys, and the demo's own
    assert tuple(v["learner.actor.hidden"]) == (1024, 512, 256)
    assert v["learner.window.horizon"] == 32 and v["eval.protocol"] == "dexhand_nominal"


def test_episode_limit_is_the_configs():
    """The episode limit is the config's or the core's, never a clip length of the family."""
    from pathlib import Path

    from nablapo.config import resolve
    from nablapo.core.config import WindowConfig
    from nablapo.tasks.dexhand.task import DexhandTask
    demo = resolve(Path(__file__).resolve().parents[1] / "configs" / "demos" / "dexhand_apple.toml")
    assert demo.values["learner.window.max_episode_steps"] == 101
    assert demo.layers["learner.window.max_episode_steps"] == "config"
    assert "learner.window.max_episode_steps" not in DexhandTask.defaults
    assert WindowConfig().max_episode_steps > 101  # what another clip gets without a value of its own


def test_demo_variants_resolve():
    """The other demos are the apple demo with their clip and its episode limit, and the checksum list has their files."""
    from pathlib import Path

    from nablapo.config import resolve
    root = Path(__file__).resolve().parents[1]
    listed = {line.split()[1] for line in (root / "scripts" / "dexhand.sha256").read_text().splitlines()
              if line and not line.startswith("#")}
    base = resolve(root / "configs" / "demos" / "dexhand_apple.toml").values
    names = {"dexhand_apple": 101, "dexhand_apple_allegro": 101, "dexhand_oakink": 85, "dexhand_oakink_allegro": 85}
    clips = set()
    for name, steps in names.items():
        r = resolve(root / "configs" / "demos" / f"{name}.toml")
        v = r.values
        assert v["learner.window.max_episode_steps"] == steps
        assert r.layers["learner.window.max_episode_steps"] == "config"
        clip = v["task.clip"]
        clips.add(clip)
        task_dir = clip.rsplit("/", 1)[0]
        assert {f"{clip}/trajectory_kinematic.npz", f"{task_dir}/scene.xml", f"{task_dir}/task_info.json"} <= listed
        differ = {k for k in v if v[k] != base[k]}
        assert differ <= {"task.clip", "learner.window.max_episode_steps"}, differ
    assert len(clips) == len(names)


@engine
def test_episode_limit(env):
    """A limit that ends every training episode before the clip's last frame is an error naming the key."""
    from nablapo.tasks.dexhand.task import DexhandTask
    task = DexhandTask(env.cfg)
    steps = env.last - int(np.nonzero(env.valid)[0].max())  # from the latest start frame to the last frame
    assert 0 < steps < env.last
    task.check_episode_limit(env, steps)
    with pytest.raises(ValueError, match=rf"learner\.window\.max_episode_steps = {steps - 1} .*at least {steps}"):
        task.check_episode_limit(env, steps - 1)
    first = env.bind({})
    first.cfg = dataclasses.replace(env.cfg, reset=dataclasses.replace(env.cfg.reset, frames="first"))
    first.valid = first._start_frames()
    task.check_episode_limit(first, env.last)
    with pytest.raises(ValueError, match=f"at least {env.last}"):
        task.check_episode_limit(first, env.last - 1)
    with pytest.raises(ValueError, match="learner.window.max_episode_steps"):  # build() applies it before the physics
        task.build({"batch_sizes": (1,), "max_episode_steps": 1})
