"""Hooks of the terrain family and their registries.

Per-env task state that is not the robot's lives in the state's `xi`, a dict {component name: {leaf: array}}. Every
leaf is replaced on a reset: the learner's reset select runs over the whole state pytree, and a fresh episode's xi is
built from every component's reset values (nothing carries over from the previous episode).

A **Component** owns some xi leaves and may act at these points, all on whole batches:

  fields(env)                 {leaf: per-env template array}: the leaves it owns and their shapes
  reset(env, key, state)      {leaf: (n, ...)}: values for fresh episodes (the extra reset init hook)
  start(env, key, state)      {} or {"qpos", "qvel", "warm"}: replaces the episode's start state (e.g. reference
                              states); called right after its reset, the kinematics and sensors follow
  update(env, prev, state)    {leaf: (n, ...)}: after each physics step, before sensing
  sense(env, state)           {leaf: (n, ...)}: after a reset, a step or a restore (sensors); one call per batch
  goal_segments / goal(env, state, keys): policy goal features with declared dims (api.Segment)
  critic_segments / critic(env, state): privileged critic features with declared dims
  mirror(env, name, x)        the left-right mirror image of its segment `name`'s values x (..., dim); every
                              component with goal or critic segments declares it (TaskEnv.mirror composes them)
  eval_reset(env, state)      {leaf: (n, ...)}: the deterministic evaluation setting of its leaves

The **gait clock** is a component (task.clock) that answers swing(env, state) -> (in swing (n, 2), swing progress
(n, 2)) and gate(env, state) -> (n,) (the clock reward's gate); the rewards read it, not a constant period.

The **command source** is a component that also answers command(env, state) -> (n, 3) [v_x, v_y, yaw rate] in the
heading frame (what rewards and the gait clock read), and the route facts progress / crossed / off_route.
A **level schedule** holds the per-type levels (a traced table) and the held-out types and levels: sample(env, key, n,
levels) draws the training tiles, update(levels, eval_stats) moves the levels on the host after an evaluation.
**Reward terms** are (name, fn, weight, gate) entries; a term with weight 0 is not computed at all.
**Metrics** are evaluation callbacks fn(env, outs) -> dict added to the evaluation record. **Evaluation scenarios**
(register_eval) are scripted-command rollouts on chosen tiles, selected by an evaluation protocol's `scenario`.

Extensions register sources, commands, level schedules, components, terms and metrics by name with the register_*
functions and select them in the task config (task.source, task.command, task.levels, task.components,
task.extra_terms).
"""

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

_SOURCES, _COMMANDS, _LEVELS, _COMPONENTS, _TERMS, _METRICS, _CLOCKS, _EVALS = {}, {}, {}, {}, {}, {}, {}, {}


def _reg(table, kind, name, obj):
    if name in table:
        raise ValueError(f"terrain {kind} {name!r} is already registered")
    table[name] = obj
    return obj


def _get(table, kind, name):
    if name not in table:
        raise KeyError(f"unknown terrain {kind} {name!r}; registered: {sorted(table)}")
    return table[name]


def register_source(name, factory):
    """factory(task_cfg) -> TerrainSource."""
    return _reg(_SOURCES, "source", name, factory)


def register_command(name, cls):
    """cls(task_cfg) -> a command-source Component."""
    return _reg(_COMMANDS, "command", name, cls)


def register_levels(name, cls):
    """cls(task_cfg, source) -> a LevelSchedule."""
    return _reg(_LEVELS, "level schedule", name, cls)


def register_component(name, cls):
    """cls(task_cfg) -> a Component."""
    return _reg(_COMPONENTS, "component", name, cls)


def register_term(name, fn, weight=0.0, gate=None, help=""):
    """A reward term fn(env, prev, state, action) -> (n,), multiplied by weight x dt (and by gate(env, prev, state)
    -> (n,) when given). Selected with task.extra_terms ("name" or "name:weight")."""
    return _reg(_TERMS, "term", name, RewardTerm(name, fn, weight, gate, help))


def register_metric(name, fn):
    """An evaluation callback fn(env, outs) -> dict of extra metrics (outs: the rollout's per-env arrays)."""
    return _reg(_METRICS, "metric", name, fn)


def register_clock(name, cls):
    """cls(task_cfg) -> a gait-clock Component."""
    return _reg(_CLOCKS, "clock", name, cls)


def register_eval(name, scenario):
    """An EvalScenario, run by evaluation protocols with scenario = name."""
    return _reg(_EVALS, "evaluation scenario", name, scenario)


def clock(name):
    return _get(_CLOCKS, "clock", name)


def scenario(name):
    return _get(_EVALS, "evaluation scenario", name)


def source(name):
    return _get(_SOURCES, "source", name)


def command(name):
    return _get(_COMMANDS, "command", name)


def levels(name):
    return _get(_LEVELS, "level schedule", name)


def component(name):
    return _get(_COMPONENTS, "component", name)


def term(name):
    return _get(_TERMS, "term", name)


def metrics():
    return dict(_METRICS)


@dataclass(frozen=True)
class RewardTerm:
    """A reward term: fn(env, prev, state, action) -> (n,), weight (x dt), optional gate(env, prev, state) -> (n,)."""
    name: str
    fn: Callable
    weight: float = 0.0
    gate: Callable | None = None
    help: str = ""


class Component:
    """A per-env state component (see the module docstring). Subclasses override what they need."""
    name = ""
    goal_segments = ()
    critic_segments = ()

    def fields(self, env):
        return {}

    def reset(self, env, key, state):
        return {}

    def update(self, env, prev, state):
        return {}

    def sense(self, env, state):
        return {}

    def goal(self, env, state, keys):
        return None

    def critic(self, env, state):
        return None

    def start(self, env, key, state):
        return {}

    def mirror(self, env, name, x):
        raise NotImplementedError(f"component {self.name!r}: no mirror of its segment {name!r}")

    def tables(self):
        return {}


@dataclass(frozen=True)
class EvalScenario:
    """A scripted evaluation: `cases` (name, tile type, level, commands) with commands a tuple of segments
    (steps, (v_x, v_y, yaw rate)) held one after the other (the command source's `scripted` maps them onto its leaves);
    envs per case; metrics(env, outs, case) -> dict of the case's numbers, outs the per-step arrays of evaluate.py."""
    name: str
    cases: tuple
    envs: int = 16
    metrics: Callable | None = None
    help: str = ""


# ---------------------------------------------------------------------------------------------------- gait clock
class GaitClock(Component):
    """The gait clock: phase in [0, 1), the feet half a period apart; a foot swings while its phase is below the swing
    share (task.gait_swing), both feet stand while the command speed |c_xy| + 0.25 |c_wz| is below 0.05 m/s. The
    period is task.gait_period, or with task.gait_period_table (speed, period, ...) pairs linear in the command speed
    (held outside). With task.clock_gate_steps > 0 the clock reward is gated off for that many steps after the command
    changes (gate_trigger), and with task.clock_reset_on_command the phase restarts at 0 then. Goal features: (sin,
    cos) of 2 pi phase. Subclasses may override period, gate_trigger, events and gate."""
    name = "clock"

    def __init__(self, cfg):
        from ..api import Segment
        self.period0, self.swing_share = float(cfg.gait_period), float(cfg.gait_swing)
        tab = np.asarray(cfg.gait_period_table, np.float32).reshape(-1, 2)
        assert len(tab) == 0 or (len(tab) >= 2 and np.all(np.diff(tab[:, 0]) > 0)), \
            "task.gait_period_table: (speed, period) pairs, speeds increasing"
        self.table = tab
        self.gate_steps, self.reset_on_cmd = int(cfg.clock_gate_steps), bool(cfg.clock_reset_on_command)
        self.goal_segments = (Segment("clock", 2, 1.0, 0.0, "gait clock (sin, cos of 2 pi phase)"),)
        self.critic_segments = self.goal_segments

    def fields(self, env):
        return {"phase": jnp.zeros(()), "cmd": jnp.zeros(3), "since": jnp.zeros((), jnp.int32)}

    def reset(self, env, key, state):
        n = state.ep.shape[0]
        return {"phase": jax.random.uniform(jax.random.fold_in(key, 1), (n,)),
                "cmd": env.command.command(env, state), "since": jnp.zeros(n, jnp.int32)}

    def eval_reset(self, env, state):
        return {"phase": jnp.zeros(state.ep.shape), "cmd": env.command.command(env, state)}

    @staticmethod
    def speed(c):
        return jnp.linalg.norm(c[:, :2], axis=-1) + 0.25 * jnp.abs(c[:, 2])

    def period(self, env, state):
        """(n,) stride period (s) of the state's command."""
        c = env.command.command(env, state)
        if len(self.table) == 0:
            return jnp.full(c.shape[:1], self.period0)
        return jnp.interp(self.speed(c), jnp.asarray(self.table[:, 0]), jnp.asarray(self.table[:, 1]))

    def gate_trigger(self, prev_cmd, cmd):
        """(n,) bool: the event that restarts the gate's step count (and, with task.clock_reset_on_command, the phase),
        from the command the clock last saw prev_cmd (n, 3) and the current one cmd (n, 3). Default: the planar command
        differs (v_x or v_y; the lane's yaw-rate command is steering, not a command change).

        In a continuous command process (commands that change a little every step) the default fires almost every
        step; the usual override is a start-from-standing trigger, |cmd_xy| rising past 0.05 m/s. Joystick-style
        gating (a gate floor and a phase-in after the trigger) belongs in a subclass that also overrides gate()."""
        return jnp.any(jnp.abs(cmd[:, :2] - prev_cmd[:, :2]) > 1e-6, -1)

    def changed(self, env, state):
        """(n,) gate_trigger of the clock's last command and the state's command."""
        return self.gate_trigger(state.xi[self.name]["cmd"], env.command.command(env, state))

    def events(self, env, prev, state):
        """(n,) bool: restart the phase at 0."""
        if self.reset_on_cmd:
            return self.changed(env, state)
        return jnp.zeros(state.ep.shape, bool)

    def update(self, env, prev, state):
        xi = prev.xi[self.name]
        ph = jnp.remainder(xi["phase"] + env.dt / self.period(env, prev), 1.0)
        ch = self.changed(env, state)
        ph = jnp.where(self.events(env, prev, state), 0.0, ph)
        return {"phase": ph, "cmd": env.command.command(env, state),
                "since": jnp.where(ch, 0, xi["since"] + 1)}

    def swing(self, env, state):
        ph = jnp.remainder(state.xi[self.name]["phase"][:, None] + jnp.asarray([0.0, 0.5]), 1.0)
        moving = self.speed(env.command.command(env, state)) > 0.05
        return (ph < self.swing_share) & moving[:, None], jnp.clip(ph / self.swing_share, 0.0, 1.0)

    def gate(self, env, state):
        if self.gate_steps <= 0:
            return None
        return (state.xi[self.name]["since"] >= self.gate_steps).astype(jnp.float32)

    def goal(self, env, state, keys):
        ph = 2.0 * np.pi * state.xi[self.name]["phase"]
        return jnp.stack([jnp.sin(ph), jnp.cos(ph)], -1)

    def critic(self, env, state):
        return self.goal(env, state, None)

    def mirror(self, env, name, x):
        """Half a period on: the feet swap."""
        return -x


# ---------------------------------------------------------------------------------------------------- lane command
class LaneCommand(Component):
    """Walk the tile's lane: a forward speed U[lo, hi] per episode and a yaw-rate command that steers back to the lane
    centre line (desired heading -clip(0.5 dy, +-0.5) rad, yaw rate 2 x the heading error clipped to +-1 rad/s).
    Success: the base passes the finish line (local x >= finish_x). Off route: |dy| > half width - 0.25 m or x
    behind -0.3 m. Goal features: [speed, yaw-rate command]."""
    name = "lane"

    def __init__(self, cfg):
        from ..api import Segment
        self.lo, self.hi = (float(v) for v in cfg.cmd_range)
        assert 0.0 < self.lo <= self.hi, "task.cmd_range: 0 < lo <= hi"
        self.goal_segments = (Segment("command", 2, 1.0, 0.0, "forward speed command (m/s), yaw-rate command (rad/s)"),)
        self.critic_segments = self.goal_segments

    def fields(self, env):
        return {"speed": jnp.zeros(())}

    def reset(self, env, key, state):
        n = state.ep.shape[0]
        return {"speed": self.lo + (self.hi - self.lo) * jax.random.uniform(jax.random.fold_in(key, 3), (n,))}

    def yaw_cmd(self, env, state):
        yaw = env.yaw(state.qpos)
        des = -jnp.clip(0.5 * (state.qpos[:, 1] - state.xi["tile"]["org"][:, 1]), -0.5, 0.5)
        err = jnp.arctan2(jnp.sin(des - yaw), jnp.cos(des - yaw))
        return jnp.clip(2.0 * err, -1.0, 1.0)

    def command(self, env, state):
        v = state.xi[self.name]["speed"]
        return jnp.stack([v, jnp.zeros_like(v), self.yaw_cmd(env, state)], -1)

    def goal(self, env, state, keys):
        c = self.command(env, state)
        return jnp.stack([c[:, 0], c[:, 2]], -1)

    def critic(self, env, state):
        return self.goal(env, state, None)

    def mirror(self, env, name, x):
        """(speed, yaw-rate command) -> (speed, -yaw-rate command)."""
        return x * jnp.asarray([1.0, -1.0])

    def scripted(self, env, state, cmd):
        """Leaves for a scripted command (n, 3): the speed is its v_x (v_y is not commanded; the yaw rate steers to the
        lane)."""
        return {"speed": cmd[:, 0]}

    def eval_reset(self, env, state):
        """Evaluation episodes: the mean speed command."""
        return {"speed": jnp.full(state.ep.shape, 0.5 * (self.lo + self.hi))}

    def progress(self, env, state):
        """Distance along the route (local x of the base)."""
        return state.qpos[:, 0] - state.xi["tile"]["org"][:, 0]

    def crossed(self, env, state):
        return self.progress(env, state) >= env.source.finish_x

    def off_route(self, env, state):
        dy = jnp.abs(state.qpos[:, 1] - state.xi["tile"]["org"][:, 1])
        return (dy > env.source.half_width - 0.25) | (self.progress(env, state) < -0.3)


# ---------------------------------------------------------------------------------------------------- levels
class StaticLevels:
    """Per-type levels without adaptation: levels[t] is the highest level open to training on type t (all levels by
    default, task.open_levels); resets draw the type uniformly over the training types and the level uniformly over
    the open levels up to the type's held-out cap. update() returns the levels unchanged."""

    def __init__(self, cfg, source):
        types = tuple(source.types)
        self.ntype, self.nlevel = len(types), int(source.levels)
        hold_t = set(cfg.holdout_types)
        bad = hold_t - set(types)
        assert not bad, f"task.holdout_types {sorted(bad)} not in the terrain"
        caps = {}
        for item in cfg.holdout_levels:
            t, lv = item.split(":")
            assert t in types, f"task.holdout_levels: {t!r} not in the terrain"
            caps[t] = int(lv) - 1
        self.row_train = np.asarray([t not in hold_t for t in types])
        self.row_cap = np.asarray([caps.get(t, self.nlevel - 1) for t in types], np.int32)
        assert self.row_train.any() and (self.row_cap >= 0).all(), "the held-out split leaves nothing to train on"
        top = self.nlevel - 1 if cfg.open_levels < 0 else min(int(cfg.open_levels), self.nlevel - 1)
        self.init_levels = np.full(self.ntype, float(top), np.float32)

    def init(self):
        return jnp.asarray(self.init_levels)

    def sample(self, env, key, n, levels):
        kt, kl = jax.random.split(key)
        rows = jnp.asarray(np.flatnonzero(self.row_train), jnp.int32)
        typ = rows[jax.random.randint(kt, (n,), 0, rows.shape[0])]
        top = jnp.minimum(jnp.floor(levels[typ]).astype(jnp.int32), jnp.asarray(self.row_cap)[typ])
        lev = jnp.minimum(jnp.floor(jax.random.uniform(kl, (n,)) * (top + 1)).astype(jnp.int32), top)
        return typ, lev

    def update(self, levels, eval_stats):
        return levels


register_command("lane", LaneCommand)
register_clock("fixed", GaitClock)
register_levels("static", StaticLevels)
