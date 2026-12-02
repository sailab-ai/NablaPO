"""The G1 terrain environment (a TaskEnv whose functions act on whole batches).

- robot: the mjlab G1 (tasks.g1) with its PD gains; actions q_sp = q0 + 0.25 effort / kp * a around the knees-bent
  default pose; 4 x 5 ms physics substeps, 50 Hz control; NablaEngine with a terrain build (task.attach_physics)
- resets (batch_reset): the level schedule draws (type, level) per env, the start pool a standing state, the source a
  spawn point on that tile; every component sets its xi leaves; then the sensors run once over the batch
- policy input: hist_len frames of 93-d proprioception (joint angles - q0, joint velocities x 0.2, pelvis angular
  velocity x 0.5, gravity in the pelvis frame, previous action) and a goal composed of the components' goal segments
  (the command source's first, then the height scan, then extensions)
- reward: the registered terms with non-zero weight (TerrainReward, task.extra_terms), each x dt; the command source
  supplies the commanded velocity the terms and the gait clock read
- termination: a non-finite or diverged step, base height above the ground below 0.40 m, pelvis up-vector z below 0.5
  (with task.lane_exit = terminate also leaving the route); truncation: the time limit, success (crossed) and leaving
  the route
- privileged critic input: clean proprioception, the components' critic segments, base linear velocity in the pelvis
  frame, base height above the ground, the soles' clearances over the ground under and ahead of them, the DR context,
  the tile (type one-hot, level / (levels - 1))

The state carries the robot (qpos, qvel, warm start, body positions) and xi, a dict of per-env leaves: "dr" (friction,
encoder bias, CoM offset), "tile" (type, level, origin), "base" (bad: the step returned a non-finite state, which is
then not taken), and one dict per component (the command source, the gait clock "clock", the height scan "scan",
extensions). The learner's reset select replaces every leaf.

Mirror (TaskEnv.mirror): the left-right reflection of the world y axis, composed per observation segment: joints
permuted left <-> right with the sign of roll and yaw joints flipped, axial vectors (-1, 1, -1), polar vectors (1, -1,
1), and every component's own segments through Component.mirror (the scan's lateral axis flipped, the yaw-rate command
negated, the clock half a period on). The action mirror is the joint map. wm_mirror / wm_mirror_ctx give the WM mode
the same maps. Auxiliary models of the learner (learner.aux) are readable as env.aux[name] inside the program.
"""

import copy
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx
from mujoco.mjx._src import math as mjm

from ..api import ObsLayout, Segment
from ..g1 import model as g1
from .hooks import RewardTerm

DT = g1.DT
PROPRIO_DIM = 93
NOISE = dict(joint_pos=0.01, joint_vel=0.5, ang_vel=0.2, gravity=0.05)
SCALE = dict(joint_vel=1 / 5.0, ang_vel=1 / 2.0)
SWING_H, SWING_AHEAD = 0.09, 0.7
FALL_HEIGHT, FALL_COS = 0.40, 0.5
PSEUDO, POLAR = g1.PSEUDO, g1.POLAR   # mirror of axial / polar body-frame vectors
BODY_POSES = ("pelvis", "torso_link", "left_wrist_yaw_link", "right_wrist_yaw_link", "left_ankle_roll_link",
              "right_ankle_roll_link")
POSTURE_W = (("shoulder", 0.5), ("elbow", 0.5), ("wrist", 0.5), ("waist", 1.0), ("hip_roll", 0.3), ("hip_yaw", 0.3),
             ("ankle_roll", 0.3), ("hip_pitch", 0.02), ("knee", 0.02), ("ankle_pitch", 0.02))


class TerrainState(NamedTuple):
    qpos: jnp.ndarray       # (n, nq)
    qvel: jnp.ndarray       # (n, nv)
    warm: jnp.ndarray       # (n, nv) solver warm start
    xpos: jnp.ndarray       # (n, nbody, 3) body positions of qpos
    index: jnp.ndarray      # (n,) start-pool index of the episode
    ep: jnp.ndarray         # (n,) steps since reset
    hist: jnp.ndarray       # (n, hist_len, 93) proprioception, newest last
    prev_a: jnp.ndarray     # (n, nu)
    xi: dict                # {"dr", "tile", "base", <component>: {leaf: (n, ...)}}
    key: jnp.ndarray        # (n, 2)


def tolerance(x, lo, margin):
    """1 for x >= lo, exp(-0.5 (d s)^2) below with d = (lo - x) / margin and s chosen so that d = 1 gives 0.1."""
    s = float(np.sqrt(-2.0 * np.log(0.1)))
    d = jnp.maximum((lo - x) / margin, 0.0)
    return jnp.exp(-0.5 * (d * s) ** 2)


def gravity_b(q):
    return mjm.rotate(jnp.array([0.0, 0.0, -1.0]), mjm.quat_inv(q))


def stand_heights(m, q0):
    """(pelvis height, ankle-roll link height) of the default pose with the lowest sole capsule on z = 0."""
    d = mujoco.MjData(m)
    d.qpos[:] = 0.0
    d.qpos[3] = 1.0
    d.qpos[7:] = q0
    mujoco.mj_kinematics(m, d)
    low = []
    for gi in range(m.ngeom):
        if "foot" not in (m.geom(gi).name or "") or m.geom_type[gi] != mujoco.mjtGeom.mjGEOM_CAPSULE:
            continue
        ax = d.geom_xmat[gi].reshape(3, 3)[:, 2] * m.geom_size[gi, 1]
        low.append(d.geom_xpos[gi, 2] - abs(ax[2]) - m.geom_size[gi, 0])
    assert low, "no foot collision capsules in the model"
    z = -min(low)
    return float(z), float(z + d.xpos[m.body("left_ankle_roll_link").id, 2])


# ---------------------------------------------------------------------------------------------------- reward terms
def _vel(env, s):
    q, v = s.qpos, s.qvel
    yaw = env.yaw(q)
    c, sn = jnp.cos(yaw), jnp.sin(yaw)
    wz = jax.vmap(lambda w, qq: mjm.rotate(w, qq)[2])(v[:, 3:6], q[:, 3:7])
    return c * v[:, 0] + sn * v[:, 1], -sn * v[:, 0] + c * v[:, 1], wz


def _dir(env, s):
    """(v_par, v_perp, |c_xy|, c) of the post-step state's velocity and the command."""
    vx, vy, _ = _vel(env, s)
    c = env.command.command(env, s)
    cn = jnp.linalg.norm(c[:, :2], axis=-1)
    d = c[:, :2] / jnp.maximum(cn, 1e-6)[:, None]
    d = jnp.where((cn > 1e-6)[:, None], d, jnp.asarray([1.0, 0.0]))
    return vx * d[:, 0] + vy * d[:, 1], -vx * d[:, 1] + vy * d[:, 0], cn, c


def t_progress(env, prev, s, a):
    vp, _, cn, _ = _dir(env, s)
    return jnp.where(cn > 1e-6, jnp.clip(vp / jnp.maximum(cn, 1e-6), -1.0, 1.0), 0.0)


def t_track(env, prev, s, a):
    vp, _, cn, _ = _dir(env, s)
    return jnp.exp(-((vp - cn) / 0.3) ** 2)


def t_lateral(env, prev, s, a):
    return _dir(env, s)[1] ** 2


def t_yaw(env, prev, s, a):
    wz = _vel(env, s)[2]
    return jnp.exp(-((wz - env.command.command(env, s)[:, 2]) / 0.5) ** 2)


def t_upright(env, prev, s, a):
    g = jax.vmap(gravity_b)(s.qpos[:, 3:7])
    return jnp.exp(-jnp.sum(g[:, :2] ** 2, -1) / 0.1)


def t_height(env, prev, s, a):
    return tolerance(s.qpos[:, 2] - env.ground(s), env.z_stand - 0.12, 0.25)


def t_clock(env, prev, s, a):
    sw, prog = env.clock.swing(env, s)
    fz = s.xpos[:, env.feet, 2] - env.foot_stand
    gf = s.xi["scan"]["gfoot"]
    ref_g = jnp.where(prog < SWING_AHEAD, gf[..., 1], gf[..., 0])
    r_sw = tolerance(fz - ref_g, SWING_H * jnp.sin(math.pi * prog), 0.06)
    r_st = jnp.exp(-((fz - gf[..., 0]) / 0.03) ** 2)
    r = jnp.sum(jnp.where(sw, r_sw, r_st), -1)
    g = env.clock.gate(env, s)
    return r if g is None else r * g


def t_slip(env, prev, s, a):
    sw, _ = env.clock.swing(env, s)
    fv = (s.xpos[:, env.feet, :2] - prev.xpos[:, env.feet, :2]) / DT
    return jnp.sum(jnp.where(sw, 0.0, jnp.sum(fv ** 2, -1)), -1)


def t_posture(env, prev, s, a):
    return jnp.sum(env.posture_w * (s.qpos[:, 7:] - env.q0) ** 2, -1)


def t_ang_vel(env, prev, s, a):
    return jnp.sum(s.qvel[:, 3:5] ** 2, -1)


def t_action_rate(env, prev, s, a):
    return jnp.sum((a - prev.prev_a) ** 2, -1)


def t_energy(env, prev, s, a):
    tau = env.kp * (env.ctrl_of(a) - prev.qpos[:, 7:]) - env.kd * prev.qvel[:, 6:]
    tau = jnp.clip(tau, -env.effort, env.effort)
    return jnp.sum(jnp.abs(tau * s.qvel[:, 6:]), -1)


def t_joint_limit(env, prev, s, a):
    q = s.qpos[:, 7:]
    return jnp.sum(jnp.maximum(q - env.soft_hi, 0.0) + jnp.maximum(env.soft_lo - q, 0.0), -1)


BASE_TERMS = (("progress", t_progress), ("track", t_track), ("lateral", t_lateral), ("yaw", t_yaw),
              ("upright", t_upright), ("height", t_height), ("clock", t_clock), ("slip", t_slip),
              ("posture", t_posture), ("ang_vel", t_ang_vel), ("action_rate", t_action_rate), ("energy", t_energy),
              ("joint_limit", t_joint_limit))
POSITIVE = ("progress", "track", "yaw", "upright", "height", "clock")


class TerrainMirror:
    """The left-right mirror of the terrain policy's and critic's inputs and of its actions (TaskEnv.mirror): hist(h),
    goal(g), critic(c), action(a) on (..., dim) arrays; mirroring twice is the identity."""

    def __init__(self, env):
        self.env = env
        self.perm, self.sign, self.nu = env.perm, env.sign, env.nu

    def joints(self, x):
        return x[..., self.perm] * self.sign

    def proprio(self, x):
        nu = self.nu
        return jnp.concatenate([self.joints(x[..., :nu]), self.joints(x[..., nu:2 * nu]),
                                x[..., 2 * nu:2 * nu + 3] * PSEUDO, x[..., 2 * nu + 3:2 * nu + 6] * POLAR,
                                self.joints(x[..., 2 * nu + 6:])], -1)

    def hist(self, h):
        sh = h.shape[:-1]
        return self.proprio(h.reshape(sh + (-1, PROPRIO_DIM))).reshape(sh + (-1,))

    def _split(self, x, parts):
        out, o = [], 0
        for owner, seg in parts:
            v = x[..., o:o + seg.dim]
            out.append(owner(seg.name, v))
            o += seg.dim
        assert o == x.shape[-1], (o, x.shape)
        return jnp.concatenate(out, -1)

    def goal(self, g):
        e = self.env
        return self._split(g, [((lambda n, v, c=c: c.mirror(e, n, v)), s) for c in e.components for s in c.goal_segments])

    def critic(self, c):
        e = self.env
        own = {"proprio": self.proprio, "base_lin_vel": lambda v: v * POLAR, "base_height": lambda v: v,
               "sole_clearance": lambda v: v[..., jnp.asarray([1, 0, 3, 2])],
               "dr_context": lambda v: v * jnp.asarray([1.0, *POLAR]), "tile_type": lambda v: v,
               "tile_level": lambda v: v}
        comp = {s.name: (lambda n, v, c=c_: c.mirror(e, n, v)) for c_ in e.components for s in c_.critic_segments}
        parts = [((lambda n, v: comp[n](n, v)) if s.name in comp else (lambda n, v: own[n](v)), s)
                 for s in e.obs.critic]
        return self._split(c, parts)

    def action(self, a):
        return self.joints(a)


class TerrainEnv:
    batched = True
    wm_state = "qpos_qvel"
    hazard_thresholds = ()

    def __init__(self, cfg, source, scene, pool, command, levels, components=(), terms=(), clock=None, rows=None):
        """cfg: TerrainConfig; source: TerrainSource; scene: the Menagerie G1 scene_mjx.xml; pool: dict(qpos, qvel,
        warm) of start states relative to the spawn point (start_pool); command: the command source; levels: the level
        schedule; components: further Components (the height scan first); terms: extra RewardTerms; clock: the gait
        clock (default GaitClock(cfg)); rows: saved start rows (start_rows) for task.start_rows_share."""
        self.cfg, self.source = cfg, source
        self.m, kp = g1.build_model(scene, cfg.solver_iterations)
        m = self.m
        dev = jax.local_devices()[0]
        self.mx = mjx.put_model(m, device=dev)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        self.d0 = mjx.put_data(m, d, device=dev)
        self.nu = self.action_dim = m.nu
        self._q0_np = g1.default_pose(m)
        self.q0 = jnp.asarray(self._q0_np, jnp.float32)
        self.kp = jnp.asarray(kp, jnp.float32)
        self.kd = jnp.asarray(-m.actuator_biasprm[:, 2], jnp.float32)
        self.effort = jnp.asarray(g1.effort_limits(m), jnp.float32)
        self.action_scale = jnp.asarray(0.25 * g1.effort_limits(m) / kp, jnp.float32)
        self.action_origin = self.q0
        self.ctrl_lo = jnp.asarray(m.actuator_ctrlrange[:, 0], jnp.float32)
        self.ctrl_hi = jnp.asarray(m.actuator_ctrlrange[:, 1], jnp.float32)
        jr = np.array([m.jnt_range[m.actuator_trnid[i, 0]] for i in range(m.nu)])
        mid, half = jr.mean(1), 0.5 * (jr[:, 1] - jr[:, 0]) * 0.9
        self.soft_lo, self.soft_hi = jnp.asarray(mid - half, jnp.float32), jnp.asarray(mid + half, jnp.float32)
        jn = g1.joint_names(m)
        self.posture_w = jnp.asarray([next((w for k, w in POSTURE_W if k in n), 0.1) for n in jn], jnp.float32)
        self.feet = np.asarray([m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id])
        self.torso_id = m.body("torso_link").id
        self.foot_pairs = np.asarray([i for i in range(m.npair)
                                      if "_foot" in m.pair(i).name and m.pair(i).name.endswith("_floor")])
        self.z_stand, self.foot_stand = stand_heights(m, self._q0_np)
        self.dt = DT
        self.types, self.ntype, self.nlevel = tuple(source.types), len(source.types), int(source.levels)
        self.command, self.level_schedule = command, levels
        if clock is None:
            from .hooks import GaitClock
            clock = GaitClock(cfg)
        self.clock = clock
        self.components = (command, clock, *components)
        names = [c.name for c in self.components]
        assert len(set(names)) == len(names) and not set(names) & {"dr", "tile", "base"}, names
        self.scan = next(c for c in components if c.name == "scan")
        span = float(source.finish_x - source.spawn_x)
        self.time_limit = int(cfg.time_limit) or int(math.ceil(1.3 * span / float(command.lo) / DT))
        self.lane_exit_term = cfg.lane_exit == "terminate"
        rw = cfg.reward
        fns = dict(BASE_TERMS)
        self.terms = tuple(RewardTerm(k, fns[k], getattr(rw, k)) for k, _ in BASE_TERMS if getattr(rw, k) != 0)
        self.terms += tuple(t for t in terms if t.weight != 0)
        best = {"clock": 2.0}  # (the clock term's largest value: both feet)
        self.max_reward = DT * sum(best.get(t.name, 1.0) * t.weight for t in self.terms
                                   if t.name in POSITIVE and t.weight > 0)
        self.pool_qpos = jnp.asarray(pool["qpos"], jnp.float32)
        self.pool_qvel = jnp.asarray(pool["qvel"], jnp.float32)
        self.pool_warm = jnp.asarray(pool["warm"], jnp.float32)
        self.n_pool = int(self.pool_qpos.shape[0])
        self.rows_share = float(cfg.start_rows_share)
        if self.rows_share > 0:
            assert rows is not None and len(rows["qpos"]), "task.start_rows_share > 0: no start rows (task.start_rows)"
            self.rows = {k: jnp.asarray(v) for k, v in rows.items()}
        self.aux = {}
        jn_all = [m.body(b).id for b in BODY_POSES]
        self.pose_bodies = np.asarray(jn_all)
        self.perm, self.sign = (jnp.asarray(x) for x in g1.mirror_maps(m))
        self.levels = levels.init()
        self.heights_backend = cfg.heights
        self.sensor_rays = False
        self.physics = None
        self.tile_org = jnp.asarray(source.origin, jnp.float32)
        nu = m.nu
        proprio = (Segment("joint_pos", nu, 1.0, NOISE["joint_pos"], "joint angles - default pose (rad)"),
                   Segment("joint_vel", nu, SCALE["joint_vel"], NOISE["joint_vel"], "joint velocities (rad/s)"),
                   Segment("ang_vel", 3, SCALE["ang_vel"], NOISE["ang_vel"], "pelvis angular velocity, body frame"),
                   Segment("gravity", 3, 1.0, NOISE["gravity"], "gravity direction in the pelvis frame"),
                   Segment("prev_action", nu, 1.0, 0.0, "previous action"))
        goal = tuple(s for c in self.components for s in c.goal_segments)
        critic = (Segment("proprio", PROPRIO_DIM), *(s for c in self.components for s in c.critic_segments),
                  Segment("base_lin_vel", 3), Segment("base_height", 1), Segment("sole_clearance", 4),
                  Segment("dr_context", 4), Segment("tile_type", self.ntype), Segment("tile_level", 1))
        self.obs = ObsLayout(proprio, int(cfg.hist_len), goal, 0, critic)
        self.wm_ctx_dim = self.scan.n

    # ---------------------------------------------------------------- tables
    def tables(self):
        """Start pool and per-type levels (traced program arguments, so a level schedule may move the levels between
        updates without recompiling), plus the components' tables."""
        t = {"pool_qpos": self.pool_qpos, "pool_qvel": self.pool_qvel, "pool_warm": self.pool_warm,
             "levels": self.levels}
        if self.rows_share > 0:
            t["rows"] = self.rows
        for c in self.components:
            t.update({f"{c.name}/{k}": v for k, v in c.tables().items()})
        return t

    def bind(self, tables):
        """The env with its tables bound; entries "aux/<name>" (the learner's auxiliary models, learner.aux) become
        env.aux[name], entries "<component>/<key>" env.bound."""
        e = copy.copy(self)
        for k, v in tables.items():
            if "/" not in k:
                setattr(e, k, v)
        e.aux = {k[4:]: v for k, v in tables.items() if k.startswith("aux/")}
        e.bound = {k: v for k, v in tables.items() if "/" in k and not k.startswith("aux/")}
        return e

    # ---------------------------------------------------------------- mirror
    def mirror(self):
        return TerrainMirror(self)

    def mirror_weight(self, state):
        """Rows of a mirror loss: every state (works on one env or a batch)."""
        return jnp.ones(jnp.shape(state.ep), jnp.float32)

    def wm_mirror(self):
        return np.asarray(self.perm), np.asarray(self.sign)

    def wm_mirror_ctx(self, ctx):
        return self.scan.mirror(self, "height_scan", ctx)

    # ---------------------------------------------------------------- geometry helpers
    @staticmethod
    def yaw(qpos):
        q = qpos[..., 3:7]
        return jnp.arctan2(2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]),
                           1 - 2 * (q[..., 2] * q[..., 2] + q[..., 3] * q[..., 3]))

    def heights(self, xy):
        """(z, slope) of the terrain below world points xy (M, 2), no gradient (task.heights)."""
        if self.heights_backend == "engine":
            from .sensors import engine_heights
            return engine_heights(xy, self.sensor_rays)
        return self.source.heights(xy)

    def kin(self, qpos):
        """(n, nbody, 3) body positions of qpos (MJX kinematics)."""
        return jax.vmap(lambda q: mjx.kinematics(self.mx, self.d0.replace(qpos=q)).xpos)(qpos)

    def body_poses(self, qpos):
        """(n, 6, 7) world position and orientation (w, x, y, z) of the bodies BODY_POSES (pelvis, torso, hands,
        feet)."""
        def one(q):
            d = mjx.kinematics(self.mx, self.d0.replace(qpos=q))
            return jnp.concatenate([d.xpos[self.pose_bodies], d.xquat[self.pose_bodies]], -1)
        return jax.vmap(one)(qpos)

    def aux_record(self, state):
        """The per-step record an auxiliary model's update receives (learner.aux): the robot state and the policy
        goal features."""
        return {"qpos": state.qpos, "qvel": state.qvel, "goal": self.goal(state)}

    def ground(self, state):
        return self.scan.ground(state)

    def swing(self, state):
        """(in swing (n, 2) bool, swing progress (n, 2)) of the gait clock component."""
        return self.clock.swing(self, state)

    def ctrl_of(self, action):
        return jnp.clip(self.q0 + self.action_scale * action, self.ctrl_lo, self.ctrl_hi)

    # ---------------------------------------------------------------- observations
    def proprio(self, qpos, qvel, xi, prev_a):
        g = jax.vmap(gravity_b)(qpos[:, 3:7])
        return jnp.concatenate([qpos[:, 7:] - self.q0 + xi["dr"]["enc_bias"], qvel[:, 6:] * SCALE["joint_vel"],
                                qvel[:, 3:6] * SCALE["ang_vel"], g, prev_a], -1)

    def _noise(self, keys):
        if self.cfg.dr.obs_noise != "on":
            return 0.0
        lim = jnp.concatenate([jnp.full(self.nu, NOISE["joint_pos"]),
                               jnp.full(self.nu, NOISE["joint_vel"] * SCALE["joint_vel"]),
                               jnp.full(3, NOISE["ang_vel"] * SCALE["ang_vel"]), jnp.full(3, NOISE["gravity"]),
                               jnp.zeros(self.nu)])
        return jax.vmap(lambda k: jax.random.uniform(jax.random.fold_in(k, 17), (PROPRIO_DIM,), minval=-1.0,
                                                     maxval=1.0))(keys) * lim

    def policy_obs(self, state, keys=None):
        n = state.ep.shape[0]
        parts = [c.goal(self, state, keys) for c in self.components if c.goal_segments]
        return state.hist.reshape(n, -1), jnp.concatenate(parts, -1)

    def goal(self, state, keys=None):
        return self.policy_obs(state, keys)[1]

    def critic_obs(self, state):
        q, xi = state.qpos, state.xi
        lin_b = jax.vmap(lambda v, qq: mjm.rotate(v, mjm.quat_inv(qq)))(state.qvel[:, :3], q[:, 3:7])
        fz = state.xpos[:, self.feet, 2] - self.foot_stand
        gf = xi["scan"]["gfoot"]
        dr = jnp.concatenate([((xi["dr"]["friction"] - 0.75) / 0.45)[:, None], xi["dr"]["com"] / 0.05], -1)
        tile = jax.nn.one_hot(xi["tile"]["ttype"], self.ntype, dtype=q.dtype)
        lev = (xi["tile"]["level"].astype(q.dtype) / max(self.nlevel - 1, 1))[:, None]
        parts = [self.proprio(q, state.qvel, xi, state.prev_a)]
        parts += [c.critic(self, state) for c in self.components if c.critic_segments]
        parts += [lin_b, (q[:, 2] - self.ground(state))[:, None], fz - gf[..., 0], fz - gf[..., 1], dr, tile, lev]
        return jnp.concatenate(parts, -1)

    # ---------------------------------------------------------------- DR
    def sample_dr(self, key, n):
        dr = self.cfg.dr
        k1, k2, k3 = jax.random.split(key, 3)
        fr = (jax.random.uniform(k1, (n,), minval=dr.friction_range[0], maxval=dr.friction_range[1])
              if dr.friction == "on" else jnp.ones(n))
        eb = (jax.random.uniform(k2, (n, self.nu), minval=dr.enc_bias_range[0], maxval=dr.enc_bias_range[1])
              if dr.enc_bias == "on" else jnp.zeros((n, self.nu)))
        lim = jnp.asarray(dr.com_range)
        com = jax.random.uniform(k3, (n, 3), minval=-lim, maxval=lim) if dr.com == "on" else jnp.zeros((n, 3))
        return {"friction": fr, "enc_bias": eb, "com": com}

    # ---------------------------------------------------------------- resets
    def batch_reset(self, key, n):
        """n fresh episodes: tiles from the level schedule, start states from the pool, spawn points from the source."""
        k1, k2, k3, k4 = jax.random.split(key, 4)
        typ, lev = self.level_schedule.sample(self, k1, n, self.levels)
        frame = jax.random.randint(k2, (n,), 0, self.n_pool)
        if self.rows_share <= 0:
            return self.reset_at(k3, typ, lev, frame)
        ka, kb = jax.random.split(k4)  # saved start rows: their tile and robot state
        use = jax.random.uniform(ka, (n,)) < self.rows_share
        j = jax.random.randint(kb, (n,), 0, self.rows["qpos"].shape[0])
        typ = jnp.where(use, self.rows["ttype"][j], typ).astype(jnp.int32)
        lev = jnp.where(use, self.rows["level"][j], lev).astype(jnp.int32)
        start = {k: self.rows[k][j] for k in ("qpos", "qvel", "warm")}
        return self.reset_at(k3, typ, lev, frame, start=(use, start))

    def start_rows(self, state):
        """Saved start rows of states (for task.start_rows: np.savez(path, **env.start_rows(states)))."""
        t = state.xi["tile"]
        return {"qpos": np.asarray(state.qpos), "qvel": np.asarray(state.qvel), "warm": np.asarray(state.warm),
                "ttype": np.asarray(t["ttype"], np.int32), "level": np.asarray(t["level"], np.int32)}

    def reset_at(self, key, typ, lev, frame, start=None):
        """Fresh episodes on tiles (typ, lev) (n,) from pool states `frame` (n,); start: (mask (n,), {qpos, qvel,
        warm}) world start states used where mask. Components then set their leaves and may replace the start state
        (Component.start); the kinematics and sensors follow."""
        n = typ.shape[0]
        kd, ks, kc, kn, kk = jax.random.split(key, 5)
        pt, yaw = jax.vmap(self.source.spawn)(typ, lev, jax.random.split(ks, n))
        q = self.pool_qpos[frame]
        c, s = jnp.cos(yaw), jnp.sin(yaw)
        x, y = q[:, 0], q[:, 1]
        qpos = q.at[:, 0].set(pt[:, 0] + c * x - s * y).at[:, 1].set(pt[:, 1] + s * x + c * y).at[:, 2].add(pt[:, 2])
        qy = jnp.stack([jnp.cos(yaw / 2), 0 * yaw, 0 * yaw, jnp.sin(yaw / 2)], -1)
        qpos = qpos.at[:, 3:7].set(jax.vmap(mjm.quat_mul)(qy, q[:, 3:7]))
        v = self.pool_qvel[frame]
        vx, vy = v[:, 0], v[:, 1]
        qvel = v.at[:, 0].set(c * vx - s * vy).at[:, 1].set(s * vx + c * vy)
        warm = self.pool_warm[frame]
        if start is not None:
            use, st0 = start
            sel = lambda a, b: jnp.where(use[:, None], a, b)  # noqa: E731
            qpos, qvel, warm = sel(st0["qpos"], qpos), sel(st0["qvel"], qvel), sel(st0["warm"], warm)
        xi = {"dr": self.sample_dr(kd, n),
              "tile": {"ttype": typ.astype(jnp.int32), "level": lev.astype(jnp.int32), "org": self.tile_org[typ, lev]},
              "base": {"bad": jnp.zeros(n, bool)}}
        for comp in self.components:
            xi[comp.name] = {k: jnp.broadcast_to(v_, (n,) + v_.shape) for k, v_ in comp.fields(self).items()}
        keys = jax.random.split(kk, n)
        z = jnp.zeros((n, self.nu))
        st = TerrainState(qpos, qvel, warm, self.kin(qpos), frame.astype(jnp.int32),
                          jnp.zeros(n, jnp.int32), jnp.zeros((n, self.cfg.hist_len, PROPRIO_DIM)), z, xi, keys)
        for i, comp in enumerate(self.components):
            kci = jax.random.fold_in(kc, i)
            st = self._merge(st, comp.name, comp.reset(self, kci, st))
            ov = comp.start(self, jax.random.fold_in(kci, 1), st)
            if ov:
                st = st._replace(**ov)
                st = st._replace(xpos=self.kin(st.qpos))
        st = self.sense(st)
        p0 = self.proprio(st.qpos, st.qvel, st.xi, z) + self._noise(jax.vmap(lambda k: jax.random.fold_in(k, 3))(keys))
        return st._replace(hist=jnp.broadcast_to(p0[:, None], st.hist.shape))

    def with_age(self, state, ages):
        return state._replace(ep=ages.astype(state.ep.dtype))

    @staticmethod
    def _merge(state, name, upd):
        if not upd:
            return state
        xi = dict(state.xi)
        xi[name] = {**xi[name], **upd}
        return state._replace(xi=xi)

    def sense(self, state):
        """Every component's sensors over the batch."""
        for comp in self.components:
            state = self._merge(state, comp.name, comp.sense(self, state))
        return state

    # ---------------------------------------------------------------- step
    def batch_step(self, state, action):
        n = state.ep.shape[0]
        phys = self.physics[n]
        out = phys.step(state.qpos, state.qvel, state.warm, self.ctrl_of(action), state.xi["dr"]["friction"],
                        state.xi["dr"]["com"])
        _, v, w, qn, xpos = out[:5]
        return self.finish(state, action, qn, v, w, xpos)

    def step(self, state, action):
        raise NotImplementedError("the terrain task steps whole batches (batch_step)")

    def finish(self, state, action, qpos, qvel, warm, xpos):
        """The next state given the physics result: a non-finite result keeps the previous state (flagged bad)."""
        bad = ~(jnp.all(jnp.isfinite(qpos), -1) & jnp.all(jnp.isfinite(qvel), -1) & jnp.all(jnp.isfinite(warm), -1))
        keep = lambda new, old: jnp.where(bad.reshape(bad.shape + (1,) * (new.ndim - 1)), old, new)  # noqa: E731
        qpos, qvel = keep(qpos, state.qpos), keep(qvel, state.qvel)
        warm, xpos = keep(warm, jnp.zeros_like(state.warm)), keep(xpos, state.xpos)
        keys = jax.vmap(lambda k: jax.random.split(k)[0])(state.key)
        xi = dict(state.xi)
        xi["base"] = {"bad": bad}
        p = self.proprio(qpos, qvel, xi, action) + self._noise(keys)
        hist = jnp.concatenate([state.hist[:, 1:], p[:, None]], 1)
        s2 = TerrainState(qpos, qvel, warm, xpos, state.index, state.ep + 1, hist, action, xi, keys)
        for comp in self.components:
            s2 = self._merge(s2, comp.name, comp.update(self, state, s2))
        return self.sense(s2)

    # ---------------------------------------------------------------- reward / termination
    def reward(self, prev, state, action):
        terms = {}
        for t in self.terms:
            v = t.fn(self, prev, state, action)
            if t.gate is not None:
                v = v * t.gate(self, prev, state)
            terms[t.name] = DT * t.weight * v
        r = 0.0
        for v in terms.values():
            r = r + v
        return jnp.where(state.xi["base"]["bad"], 0.0, r), terms

    def upright_cos(self, state):
        return -jax.vmap(gravity_b)(state.qpos[:, 3:7])[:, 2]

    def fell(self, state):
        q, v = state.qpos, state.qvel
        bad = state.xi["base"]["bad"] | ~jnp.all(jnp.isfinite(q), -1) | ~jnp.all(jnp.isfinite(v), -1)
        bad = bad | (jnp.max(jnp.abs(v), -1) > 100.0)
        return bad | (q[:, 2] - self.ground(state) < FALL_HEIGHT) | (self.upright_cos(state) < FALL_COS)

    def terminated(self, state):
        t = self.fell(state)
        return (t | self.command.off_route(self, state)) if self.lane_exit_term else t

    def truncated(self, state):
        return (state.ep >= self.time_limit) | self.command.crossed(self, state) | self.command.off_route(self, state)

    def hazard_features(self, state):
        return jnp.zeros((state.ep.shape[0], 0))

    def survival(self, state, tau=(0.02, 0.04)):
        """Smooth stand-in of the fall tests, 1 at the standing pose: min(1, sig(m_h / tau_h) / sig(m_h0 / tau_h)) x
        min(1, sig(m_c / tau_c) / sig(m_c0 / tau_c)), m_h the base height above the ground minus 0.40 m, m_c the
        pelvis up-vector z minus 0.5."""
        th, tc = tau
        mh = state.qpos[:, 2] - self.ground(state) - FALL_HEIGHT
        mc = self.upright_cos(state) - FALL_COS
        sh = jax.nn.sigmoid(mh / th) / jax.nn.sigmoid((self.z_stand - FALL_HEIGHT) / th)
        sc = jax.nn.sigmoid(mc / tc) / jax.nn.sigmoid((1.0 - FALL_COS) / tc)
        return jnp.minimum(sh, 1.0) * jnp.minimum(sc, 1.0)

    # ---------------------------------------------------------------- replay rows
    @staticmethod
    def compact(state):
        """The arrays that determine a state (body positions and sensor readings are recomputed by restore)."""
        return dict(qpos=state.qpos, qvel=state.qvel, warm=state.warm, index=state.index, ep=state.ep,
                    hist=state.hist, prev_a=state.prev_a, xi=state.xi, key=state.key)

    def restore(self, row):
        """A full state from a compact() row, with its kinematics and sensors recomputed."""
        st = TerrainState(row["qpos"], row["qvel"], row["warm"], self.kin(row["qpos"]), row["index"], row["ep"],
                          row["hist"], row["prev_a"], row["xi"], row["key"])
        return self.sense(st)

    def restart(self, row):
        """A fresh episode from a saved state row (replay rows, recorded states): restored, step count 0."""
        st = self.restore(row)
        return st._replace(ep=jnp.zeros_like(st.ep))

    # ---------------------------------------------------------------- WM mode (batched)
    def wm_layout(self):
        return self.m, 0, DT

    def wm_vec(self, state):
        return jnp.concatenate([state.qpos, state.qvel], -1)

    def wm_action(self, state, action):
        return action

    def wm_ctx(self, state):
        """The height scan relative to the base (its policy feature), without gradient: the terrain context."""
        return jax.lax.stop_gradient(self.scan.obs(self, state))

    def wm_next(self, state, x, action):
        nq = self.m.nq
        q, v = x[:, :nq], x[:, nq:]
        return self.finish(state, action, q, v, state.warm, self.kin(q))

    def wm_replace(self, s2, x):
        """s2 with its [qpos, qvel] carrying x's derivatives: body positions, the newest proprioception and the sensors
        recomputed from x, their values kept (sg(old) + new - sg(new))."""
        sg = jax.lax.stop_gradient
        nq = self.m.nq
        q, v = x[:, :nq], x[:, nq:]
        mix = lambda old, new: sg(old) + new - sg(new)  # noqa: E731
        xp = self.kin(q)
        p_new = self.proprio(q, v, s2.xi, s2.prev_a)
        s = s2._replace(qpos=mix(s2.qpos, q), qvel=mix(s2.qvel, v), xpos=mix(s2.xpos, xp),
                        hist=s2.hist.at[:, -1].set(mix(s2.hist[:, -1], p_new)))
        sensed = self.sense(s2._replace(qpos=q, qvel=v, xpos=xp))
        xi = dict(s.xi)
        for comp in self.components:
            new = sensed.xi[comp.name]
            xi[comp.name] = jax.tree_util.tree_map(
                lambda a, b: mix(a, b) if jnp.issubdtype(jnp.asarray(a).dtype, jnp.floating) else a,
                s.xi[comp.name], new)
        return s._replace(xi=xi)
