"""A toy task for CPU tests of the learner and the baselines: a 1-D point mass follows a reference trajectory of a
two-clip library (pure JAX, no simulator). Registered as task family "toy" by register()."""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from nablapo.config.schema import opt
from nablapo.tasks.api import Built, ObsLayout, SamplerSpace, Segment, Task, Term

CLIP = 40  # frames per clip
DT = 0.02


@dataclass(frozen=True)
class ToyConfig:
    family: str = opt("toy", "task family", choices=("toy",))
    gain: float = opt(5.0, "action -> acceleration gain", min=0.0)


class State(NamedTuple):
    pos: jnp.ndarray
    vel: jnp.ndarray
    index: jnp.ndarray
    ep: jnp.ndarray
    prev_a: jnp.ndarray
    key: jnp.ndarray


class ToyEnv:
    action_dim = 1
    action_scale = np.ones(1, np.float32)
    action_origin = np.zeros(1, np.float32)
    obs = ObsLayout(history=(Segment("pos_vel_err", 2),), history_len=1, goal=(Segment("ref", 2),),
                    critic=(Segment("state", 4),))
    dt = DT
    max_reward = 1.0
    wm_state = None
    hazard_thresholds = (1.0,)

    def __init__(self, gain):
        self.gain = gain
        t = np.arange(2 * CLIP) % CLIP
        self.ref = np.where(np.arange(2 * CLIP) < CLIP, 0.5 * np.sin(t / 6.0), 0.3 * np.cos(t / 4.0)).astype(np.float32)
        self.last = np.repeat(np.array([CLIP - 1, 2 * CLIP - 1]), CLIP)
        self._t = None

    def tables(self):
        return {"ref": jnp.asarray(self.ref)}

    def bind(self, tables):
        import copy
        e = copy.copy(self)
        e._t = tables
        return e

    def reset(self, key, start):
        k1, k2 = jax.random.split(key)
        pos = self._t["ref"][start] + 0.02 * jax.random.normal(k1)
        return State(pos, jnp.zeros(()), jnp.asarray(start, jnp.int32), jnp.zeros((), jnp.int32), jnp.zeros(1), k2)

    def _ref(self, i):
        return self._t["ref"][i], self._t["ref"][jnp.minimum(i + 1, jnp.asarray(self.last)[i])]

    def policy_obs(self, s, key):
        r0, r1 = self._ref(s.index)
        return jnp.stack([s.vel, s.pos - r0]), jnp.stack([r0, r1])

    def critic_obs(self, s):
        r0, r1 = self._ref(s.index)
        return jnp.stack([s.pos, s.vel, r0, r1])

    def step(self, s, a):
        vel = s.vel + self.gain * jnp.clip(a[0], -1.0, 1.0) * DT
        idx = jnp.minimum(s.index + 1, jnp.asarray(self.last)[s.index])
        return State(s.pos + vel * DT, vel, idx, s.ep + 1, a, s.key)

    def reward(self, prev, s, a):
        e = (s.pos - self._t["ref"][s.index]) ** 2
        terms = {"track": jnp.exp(-e / 0.01), "action_rate": jnp.sum((a - prev.prev_a) ** 2)}
        return DT * (terms["track"] - 0.01 * terms["action_rate"]), terms

    def terminated(self, s):
        return jnp.abs(s.pos - self._t["ref"][s.index]) > 1.0

    def truncated(self, s):
        return s.index >= jnp.asarray(self.last)[s.index]

    def hazard_features(self, s):
        e = jnp.abs(s.pos - self._t["ref"][s.index])
        return jnp.stack([1.0 - e, s.vel])

    def compact(self, s):
        return s._asdict()

    def restore(self, row):
        return State(**row)


class ToyTask(Task):
    name = "toy"
    Config = ToyConfig
    reward_terms = (Term("track", weight=1.0), Term("action_rate", weight=-0.01))
    termination_terms = (Term("error", help="|pos - ref| > 1"),)

    def build(self, ctx):
        env = ToyEnv(self.cfg.gain)
        valid = np.ones(2 * CLIP, bool)
        valid[[CLIP - 1, 2 * CLIP - 1]] = False
        space = SamplerSpace("library", 2 * CLIP, clip_starts=np.array([0, CLIP]), clip_lengths=np.array([CLIP, CLIP]),
                             bin_size=10, valid=valid)
        return Built(env=env, space=space, record={"physics": {"backend": "toy"}, "clips": 2, "frames": 2 * CLIP},
                     batch_sizes=tuple(ctx["batch_sizes"]))


def register():
    from nablapo.tasks import registry
    if "toy" not in registry.names():
        registry.register("toy", ToyTask)
