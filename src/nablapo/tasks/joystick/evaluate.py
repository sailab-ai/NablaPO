"""Joystick evaluation: every command case of the protocol, held from a standing start for `steps` control steps,
`reps` environments per case, with the deterministic actor; DR off (dr = "off") or the training config's DR terms
(dr = "train").

Per case, over the steps after `settle` while the robot has not fallen: the realized velocity (mean pelvis velocity in
the heading frame and mean yaw rate) against the command, and the falls (terminations). Summary: lin_err (mean over
cases of |mean v_xy - c_xy|, m/s), yaw_err (mean of |mean w_z - c_wz|, rad/s), falls (environments that fell),
fall_frac, and the per-case values with the shares of steps with both feet in contact (double support) and with
none (flight), contact = the lowest sole point within task.terms.swing_low of the floor.
"""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
from mujoco.mjx._src import math as mjm

from ...core.windows import batched
from ..g1 import dr as g1dr
from ..tracking.env import yaw_quat


def _vel(s):
    q = s.dx.qpos[3:7]
    v = mjm.rotate(s.dx.qvel[:3], mjm.quat_inv(yaw_quat(q)))
    return jnp.stack([v[0], v[1], mjm.rotate(s.dx.qvel[3:6], q)[2]])


class JoystickEvaluator:
    """evaluate(actor_params) -> summary dict. wrap: optional env -> env applied to the evaluation env with its physics
    (a task whose actor sees another observation layout of the same episodes)."""

    def __init__(self, task, protocol, actor_spec, wrap=None):
        from ...nets import actor as actor_net
        assert protocol["family"] == "joystick", protocol
        cases = np.asarray(protocol["cases"], np.float32).reshape(-1, 3)
        reps = int(protocol.get("reps", 1))
        self.cases, self.reps = cases, reps
        cmds = np.repeat(cases, reps, 0)
        cfg = dataclasses.replace(task.cfg, solver_iterations=int(protocol.get("solver_iterations",
                                                                               task.cfg.solver_iterations)),
                                  physics=protocol.get("physics", task.cfg.physics))
        if protocol.get("dr", "off") == "off":
            cfg = dataclasses.replace(cfg, dr=g1dr.off(cfg.dr))
        etask = type(task)(cfg)
        env = etask.make_env(eval_cmds=cmds)
        n = len(cmds)
        etask.attach_physics(env, (n,), train=protocol.get("physics", "engine") == "engine")
        if wrap is not None:
            env = wrap(env)
        self.env, self.protocol, self.n = env, protocol, n
        self.names = [f"vx{c[0]:+.2f}_vy{c[1]:+.2f}_wz{c[2]:+.2f}" for c in cases]
        spec = dataclasses.replace(actor_spec, precision=protocol.get("precision", "fp32"))
        act_apply = actor_net.make(spec)[0]
        steps, settle = int(protocol.get("steps", 500)), int(protocol.get("settle", 100))
        self.key = jax.random.PRNGKey(int(protocol.get("seed", 1)))

        @jax.jit
        def run(actor, key, tables):
            f = batched(env, tables)
            k0, k1 = jax.random.split(key)
            s = f["reset"](jax.random.split(k0, n), jnp.arange(n, dtype=jnp.int32))

            def body(c, xs):
                t, k = xs
                s, alive, vsum, cnt, csum = c
                hist, goal = f["policy_obs"](s, jax.random.split(k, n))
                s2 = f["step"](s, act_apply(actor, hist, goal))
                alive = alive & ~f["terminated"](s2)
                use = alive & (t >= settle)
                vsum = vsum + jnp.where(use[:, None], jax.vmap(_vel)(s2), 0.0)
                nc = jnp.sum(jax.vmap(env.sole_low)(s2.dx) < cfg.terms.swing_low, -1)
                csum = csum + jnp.where(use[:, None], jnp.stack([nc == 2, nc == 0], -1), 0.0)
                return (s2, alive, vsum, cnt + use, csum), None

            init = (s, jnp.ones(n, bool), jnp.zeros((n, 3)), jnp.zeros(n), jnp.zeros((n, 2)))
            (_, alive, vsum, cnt, csum), _ = jax.lax.scan(body, init, (jnp.arange(steps), jax.random.split(k1, steps)))
            return alive, vsum, cnt, csum
        self.fn = run

    def evaluate(self, actor):
        with jax.default_matmul_precision("highest"):
            alive, vsum, cnt, csum = jax.device_get(self.fn(actor, self.key, self.env.tables()))
        R, C = self.reps, len(self.cases)
        alive = np.asarray(alive).reshape(C, R)
        v = (np.asarray(vsum) / np.maximum(np.asarray(cnt), 1)[:, None]).reshape(C, R, 3)
        ok = np.asarray(cnt).reshape(C, R) > 0
        cs = (np.asarray(csum) / np.maximum(np.asarray(cnt), 1)[:, None]).reshape(C, R, 2)
        per = []
        for i, c in enumerate(self.cases):
            vm = v[i][ok[i]].mean(0) if ok[i].any() else np.full(3, np.nan)
            per.append({"case": self.names[i], "cmd": c.tolist(), "realized": np.round(vm, 4).tolist(),
                        "lin_err": round(float(np.linalg.norm(vm[:2] - c[:2])), 4),
                        "yaw_err": round(float(abs(vm[2] - c[2])), 4), "falls": int((~alive[i]).sum()),
                        "double_support": round(float(cs[i][ok[i], 0].mean()), 4) if ok[i].any() else None,
                        "flight": round(float(cs[i][ok[i], 1].mean()), 4) if ok[i].any() else None})
        lin = [p["lin_err"] for p in per if np.isfinite(p["lin_err"])]
        yaw = [p["yaw_err"] for p in per if np.isfinite(p["yaw_err"])]
        falls = int((~alive).sum())
        return {"lin_err": float(np.mean(lin)) if lin else float("nan"), "lin_err_max": float(np.max(lin)) if lin
                else float("nan"), "yaw_err": float(np.mean(yaw)) if yaw else float("nan"),
                "yaw_err_max": float(np.max(yaw)) if yaw else float("nan"), "falls": falls,
                "fall_frac": falls / alive.size, "episodes": int(alive.size), "per_case": per}
