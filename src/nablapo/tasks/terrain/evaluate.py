"""Terrain evaluation.

Lanes (a protocol without `scenario`): deterministic episodes spread evenly over every (type, level) tile (held-out
ones included), the training env without DR and observation noise, every component's evaluation setting (lane: the
mean speed command; clock: phase 0), start states spread over the pool; each runs until it crosses, falls, leaves the
route or reaches the time limit. Per type and level: the share of episodes that crossed (success) and that fell
(falls); per type the highest level up to which every level has at least 80 % success (-1: not the first); the mean
undiscounted return; plus the metrics of the registered callbacks (hooks.register_metric) and of components with a
metrics() method.

Scenarios (a protocol with `scenario = <name>`, hooks.register_eval): scripted commands on chosen tiles for a fixed
number of steps (an episode stops at a fall). Per case: falls, the mean heading-frame forward speed and its error to
the command over each segment after its first second, and the scenario's own metrics.

Metric callbacks receive the per-env arrays (type, level, crossed, fell, progress, ret, steps) and, at the control
rate (steps, n, ...): qpos, qvel, the command [v_x, v_y, yaw rate], alive, foot contact (sole within 2 cm of the
ground under it) and the poses (position, quaternion w x y z) of the bodies env.BODY_POSES (pelvis, torso, hands, feet).
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from . import hooks
from .env import BODY_POSES

CONTACT_GAP = 0.02


def tile_metrics(env, out):
    """The evaluation record of one lane rollout's per-env arrays (type, level, crossed, fell, progress, ret, steps)."""
    o = {k: np.asarray(v) for k, v in jax.device_get({k: out[k] for k in
                                                      ("type", "level", "crossed", "fell", "progress", "ret")}).items()}
    nt, nl = env.ntype, env.nlevel
    idx = o["type"] * nl + o["level"]
    cnt = np.maximum(np.bincount(idx, minlength=nt * nl).reshape(nt, nl), 1)
    succ = np.bincount(idx, weights=o["crossed"].astype(np.float64), minlength=nt * nl).reshape(nt, nl) / cnt
    falls = np.bincount(idx, weights=o["fell"].astype(np.float64), minlength=nt * nl).reshape(nt, nl) / cnt
    span = env.source.finish_x - env.source.spawn_x
    rec = {"return": float(np.mean(o["ret"])), "success": float(np.mean(o["crossed"])),
           "falls": float(np.mean(o["fell"])),
           "progress": float(np.mean(np.clip((o["progress"] - env.source.spawn_x) / span, 0.0, 1.0))),
           "episodes": int(len(idx)),
           "success_by_level": {t: [round(float(v), 4) for v in succ[i]] for i, t in enumerate(env.types)},
           "falls_by_level": {t: [round(float(v), 4) for v in falls[i]] for i, t in enumerate(env.types)},
           "level": {t: int(np.cumprod(succ[i] >= 0.8).sum()) - 1 for i, t in enumerate(env.types)}}
    for t in env.types:
        rec[f"success/{t}"] = float(np.mean(succ[env.types.index(t)]))
    sched = env.level_schedule
    if hasattr(sched, "row_train"):
        tr = sched.row_train[o["type"]] & (o["level"] <= sched.row_cap[o["type"]])
        if not tr.all():
            rec["success_train"] = float(np.mean(o["crossed"][tr]))
            rec["success_heldout"] = float(np.mean(o["crossed"][~tr]))
    return rec


def callbacks(env):
    out = [c.metrics for c in env.components if hasattr(c, "metrics")]
    return out + list(hooks.metrics().values())


def _forward_speed(qpos, qvel):
    q = qpos[..., 3:7]
    yaw = np.arctan2(2 * (q[..., 0] * q[..., 3] + q[..., 1] * q[..., 2]), 1 - 2 * (q[..., 2] ** 2 + q[..., 3] ** 2))
    return np.cos(yaw) * qvel[..., 0] + np.sin(yaw) * qvel[..., 1]


def scenario_metrics(env, sc, cases, segs, out):
    """Per case: falls, and per command segment the mean forward speed and |speed - command| over its steps after
    the first second (alive envs)."""
    o = jax.device_get(out)
    rec = {"falls": float(np.mean(o["fell"])), "cases": {}}
    case = np.asarray(o["case"])
    vx = _forward_speed(np.asarray(o["qpos"]), np.asarray(o["qvel"]))  # (T, n)
    alive = np.asarray(o["alive"])
    for ci, (name, _, _, segments) in enumerate(cases):
        m = case == ci
        r = {"falls": float(np.mean(np.asarray(o["fell"])[m])), "segments": []}
        t0 = 0
        for steps, cmd in segments:
            a = t0 + min(50, steps // 2)
            w = alive[a:t0 + steps][:, m]
            v = vx[a:t0 + steps][:, m]
            cnt = max(int(w.sum()), 1)
            r["segments"].append({"command": list(cmd), "speed": round(float((v * w).sum() / cnt), 4),
                                  "speed_err": round(float((np.abs(v - cmd[0]) * w).sum() / cnt), 4)})
            t0 += steps
        if sc.metrics is not None:
            r.update(sc.metrics(env, o, ci))
        rec["cases"][name] = r
    return rec


class TerrainEvaluator:
    def __init__(self, task, protocol, actor_spec):
        from ...nets import actor as actor_net
        env = task.eval_env(task.built_env)
        self.env = env
        self.act = actor_net.make(dataclasses.replace(actor_spec, precision=protocol.get("precision",
                                                                                        actor_spec.precision)))[0]
        self.seed = int(protocol.get("seed", 1))
        self.scenario = hooks.scenario(protocol["scenario"]) if protocol.get("scenario") else None
        if self.scenario is None:
            tiles = env.ntype * env.nlevel
            n = int(protocol.get("envs", 8 * tiles))
            n = max(tiles, (n // tiles) * tiles)
            k = np.arange(n) % tiles
            typ, lev, case = k // env.nlevel, k % env.nlevel, np.zeros(n, np.int32)
            self.names = [f"{t}/{lv}" for t in env.types for lv in range(env.nlevel)]
            steps, cmd_tab, full = env.time_limit, None, bool(callbacks(env))
        else:
            sc = self.scenario
            per = int(protocol.get("envs", sc.envs))
            cases = [c for c in sc.cases]
            for _, tname, _, _ in cases:
                assert tname in env.types, f"evaluation scenario {sc.name}: type {tname!r} not in the terrain"
            n = per * len(cases)
            case = np.repeat(np.arange(len(cases)), per).astype(np.int32)
            typ = np.asarray([env.types.index(cases[c][1]) for c in case])
            lev = np.asarray([min(int(cases[c][2]), env.nlevel - 1) for c in case])
            steps = max(sum(s for s, _ in c[3]) for c in cases)
            cmd_tab = np.zeros((steps, n, 3), np.float32)
            for i, c in enumerate(case):
                t0 = 0
                for s, cm in cases[c][3]:
                    cmd_tab[t0:t0 + s, i] = cm
                    t0 += s
                cmd_tab[t0:, i] = cases[c][3][-1][1]
            self.names, self.cases, full = [c[0] for c in cases], cases, True
        task.attach_physics(env, (n,))
        self.n = n
        typ, lev = jnp.asarray(typ, jnp.int32), jnp.asarray(lev, jnp.int32)
        frame = jnp.asarray((np.arange(n) * 7919) % env.n_pool, jnp.int32)
        seed, scripted = self.seed, cmd_tab is not None
        cmd_j = jnp.asarray(cmd_tab) if scripted else jnp.zeros((steps, 1, 3))
        act = self.act

        @jax.jit
        def run(actor, tables):
            e = env.bind(tables)
            s = e.reset_at(jax.random.PRNGKey(seed), typ, lev, frame)
            for c in e.components:
                if hasattr(c, "eval_reset"):
                    s = e._merge(s, c.name, c.eval_reset(e, s))

            def body(c, cmd_t):
                s, alive, crossed, fell, prog, ret, nal = c
                if scripted:
                    s = e._merge(s, e.command.name, e.command.scripted(e, s, cmd_t))
                hist, goal = e.policy_obs(s)
                a = act(actor, hist, goal)
                s2 = e.batch_step(s, a)
                if scripted:  # the command of the step, also in the stepped state
                    s2 = e._merge(s2, e.command.name, e.command.scripted(e, s2, cmd_t))
                r, _ = e.reward(s, s2, a)
                ret = ret + jnp.where(alive, r, 0.0)
                nal = nal + alive.astype(jnp.float32)
                prog = jnp.where(alive, jnp.maximum(prog, e.command.progress(e, s2)), prog)
                term = e.fell(s2)
                cr = e.command.crossed(e, s2)
                crossed = crossed | (alive & cr & ~term)
                fell = fell | (alive & term)
                go = alive & ~term
                if not scripted:
                    go = go & ~cr & ~e.command.off_route(e, s2) & (s2.ep < e.time_limit)
                rec = {}
                if full:
                    fz = s2.xpos[:, e.feet, 2] - e.foot_stand
                    rec = {"qpos": s2.qpos, "qvel": s2.qvel, "command": e.command.command(e, s2), "alive": alive,
                           "contact": fz - s2.xi["scan"]["gfoot"][..., 0] < CONTACT_GAP,
                           "body_pose": e.body_poses(s2.qpos)}
                s = jax.tree_util.tree_map(
                    lambda x, y: jnp.where(alive.reshape(alive.shape + (1,) * (x.ndim - 1)), x, y), s2, s)
                return (s, go, crossed, fell, prog, ret, nal), rec
            z, no = jnp.zeros(n), jnp.zeros(n, bool)
            c0 = (s, jnp.ones(n, bool), no, no, e.command.progress(e, s), z, z)
            (s, _, crossed, fell, prog, ret, nal), recs = jax.lax.scan(body, c0, cmd_j if scripted else None,
                                                                       length=steps)
            return dict(type=typ, level=lev, case=jnp.asarray(case), crossed=crossed, fell=fell, progress=prog,
                        ret=ret, steps=nal, **recs)
        self.fn, self.tables = run, env.tables()

    def evaluate(self, actor):
        out = self.fn(actor, self.tables)
        env = self.env
        if self.scenario is not None:
            rec = scenario_metrics(env, self.scenario, self.cases, None, out)
            rec["return"] = float(np.mean(np.asarray(out["ret"])))
        else:
            rec = tile_metrics(env, out)
            for fn in callbacks(env):
                rec.update(fn(env, out))
        if self.task_hook is not None:
            self.task_hook(rec)
        return rec

    task_hook = None


def _seg(v, steps):
    return (steps, (float(v), 0.0, 0.0))


hooks.register_eval("stand_step", hooks.EvalScenario(
    "stand_step", tuple((f"stand_step_{v}", "flat", 0, ((50, (0.0, 0.0, 0.0)), _seg(v, 200))) for v in (0.5, 0.75, 1.0)),
    help="flat level 0: 1 s with a zero command, then a step to v = 0.5 / 0.75 / 1.0 m/s held for 4 s"))
hooks.register_eval("flat_steady", hooks.EvalScenario(
    "flat_steady", tuple((f"steady_{v}", "flat", 0, (_seg(v, 250),)) for v in (0.3, 0.6, 1.0)),
    help="flat level 0: a steady command of 0.3 / 0.6 / 1.0 m/s for 5 s"))

__all__ = ["BODY_POSES", "TerrainEvaluator", "tile_metrics", "scenario_metrics"]
