"""Generic domain-randomisation terms of the G1 tasks: pushes, PD-gain scaling, one-step action delay, foot friction,
encoder bias, centre-of-mass offset, observation noise and reset noise.

Each term is a DRTerm (tasks.api) with its site, its generic default range and a sampling function, and a pair of
fields in G1DR (the [task.dr] section): the switch (`on` / `off`, default off) and its range. A task draws the
per-episode values with `sample_episode` and applies the per-step terms (pushes, observation noise) itself.
"""

from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp

from ...config.schema import opt
from ..api import DRTerm

ONOFF = ("on", "off")
# uniform half-widths of the observation noise (proprioception, before scaling) and of the reset perturbation
OBS_NOISE = dict(joint_pos=0.01, joint_vel=0.5, ang_vel=0.2, gravity=0.05)
RESET_NOISE = dict(root_pos=(0.05, 0.05, 0.01), root_rpy=(0.1, 0.1, 0.2), root_vel=(0.5, 0.5, 0.2, 0.52, 0.52, 0.78),
                   joint_pos=0.1)


def _uniform(key, rng, shape=()):
    lo, hi = rng
    return jax.random.uniform(key, shape, minval=lo, maxval=hi)


def sample_friction(key, rng):
    """() foot-floor friction ~ U[rng]."""
    return _uniform(key, rng)


def sample_enc_bias(key, rng, nu):
    """(nu,) joint-encoder bias ~ U[rng] per joint (rad)."""
    return _uniform(key, rng, (nu,))


def sample_com(key, half):
    """(3,) torso centre-of-mass offset ~ U[-half, half] per axis (m)."""
    h = jnp.asarray(half, jnp.float32)
    return jax.random.uniform(key, (3,), minval=-h, maxval=h)


def sample_kp_scale(key, rng, nu):
    """(nu,) per-joint stiffness scale ~ U[rng]."""
    return _uniform(key, rng, (nu,))


def sample_delay(key, prob):
    """() 1.0 with probability prob (the episode's actions are applied one control step late), else 0.0."""
    return (jax.random.uniform(key) < prob).astype(jnp.float32)


def sample_push(key, vmax, yaw_max):
    """(4,) a push: horizontal base-velocity change (x, y) of magnitude vmax sqrt(U) in a uniform direction (m/s, world),
    a yaw-rate change ~ U[-yaw_max, yaw_max] (rad/s), and 1."""
    k1, k2, k3 = jax.random.split(key, 3)
    ang = jax.random.uniform(k1, (), minval=-jnp.pi, maxval=jnp.pi)
    mag = vmax * jnp.sqrt(jax.random.uniform(k2))
    dyaw = yaw_max * jax.random.uniform(k3, (), minval=-1.0, maxval=1.0)
    return jnp.stack([mag * jnp.cos(ang), mag * jnp.sin(ang), dyaw, jnp.float32(1.0)])


def sample_push_interval(key, steps):
    """() control steps until the next push ~ U{steps[0], ..., steps[1] - 1}."""
    return jax.random.randint(key, (), int(steps[0]), int(steps[1])).astype(jnp.float32)


DR_TERMS = (
    DRTerm("push", sample_push, site="post_step", default=(1.0, 0.6, 150, 400),
           help="instantaneous base-velocity pushes: horizontal change up to push_vel m/s and yaw-rate change up to "
                "push_yaw rad/s, every U[push_steps] control steps"),
    DRTerm("kp_scale", sample_kp_scale, site="ctrl", default=(0.8, 1.2),
           help="per-joint PD stiffness scale k: the setpoint becomes q + k (u - q), which scales the P torque by k"),
    DRTerm("action_delay", sample_delay, site="ctrl", default=(0.5,),
           help="the previous action is applied (one control step late) in a share delay_prob of the episodes"),
    DRTerm("friction", sample_friction, site="episode", default=(0.3, 1.2), help="foot-floor tangential friction"),
    DRTerm("enc_bias", sample_enc_bias, site="obs", default=(-0.01, 0.01),
           help="constant joint-encoder bias added to the observed joint angles (rad)"),
    DRTerm("com", sample_com, site="episode", default=(0.025, 0.05, 0.05),
           help="torso centre-of-mass offset half-widths in x, y, z (m)"),
    DRTerm("obs_noise", None, site="obs", default=tuple(OBS_NOISE.values()),
           help="uniform noise on the proprioception: joint angles, joint velocities, angular velocity, gravity"),
    DRTerm("reset_noise", None, site="reset", default=(),
           help="uniform perturbation of the reset state: root position and orientation, root velocity, joint angles"),
)
DR_NAMES = tuple(t.name for t in DR_TERMS)


@dataclass(frozen=True)
class G1DR:
    """Generic domain randomisation of the G1 tasks; every term is off unless a config turns it on."""
    push: str = opt("off", "instantaneous base-velocity pushes (post-step)", choices=ONOFF, bitwise=True)
    push_vel: float = opt(1.0, "largest horizontal velocity change of a push (m/s); magnitude push_vel sqrt(U)",
                          min=0.0, bitwise=True)
    push_yaw: float = opt(0.6, "largest yaw-rate change of a push (rad/s), uniform in +-push_yaw", min=0.0,
                          bitwise=True)
    push_steps: tuple[int, ...] = opt((150, 400), "control steps between pushes, uniform in [lo, hi)", min=1,
                                      bitwise=True)
    kp_scale: str = opt("off", "per-joint PD stiffness scale (setpoint q + k (u - q))", choices=ONOFF, bitwise=True)
    kp_range: tuple[float, ...] = opt((0.8, 1.2), "uniform range of the stiffness scale k", min=0.0, bitwise=True)
    action_delay: str = opt("off", "one-step action delay in a share of the episodes", choices=ONOFF, bitwise=True)
    delay_prob: float = opt(0.5, "share of episodes whose actions are applied one control step late", min=0.0,
                            max=1.0, bitwise=True)
    friction: str = opt("off", "foot-floor friction per episode (off: 1.0)", choices=ONOFF, bitwise=True)
    friction_range: tuple[float, ...] = opt((0.3, 1.2), "uniform range of the foot-floor friction", bitwise=True)
    enc_bias: str = opt("off", "constant joint-encoder bias on the observed joint angles", choices=ONOFF, bitwise=True)
    enc_bias_range: tuple[float, ...] = opt((-0.01, 0.01), "uniform range of the encoder bias (rad)", bitwise=True)
    com: str = opt("off", "torso centre-of-mass offset per episode", choices=ONOFF, bitwise=True)
    com_range: tuple[float, ...] = opt((0.025, 0.05, 0.05), "half-widths of the uniform torso CoM offset in x, y, z (m)",
                                       bitwise=True)
    obs_noise: str = opt("off", "uniform noise on the proprioception (joint angles 0.01 rad, joint velocities 0.5 rad/s, "
                                "angular velocity 0.2 rad/s, gravity 0.05)", choices=ONOFF, bitwise=True)
    reset_noise: str = opt("off", "uniform perturbation of the reset state (root position 0.05/0.05/0.01 m, roll/pitch/"
                                  "yaw 0.1/0.1/0.2 rad, root velocity, joint angles 0.1 rad)", choices=ONOFF,
                           bitwise=True)


class Episode(NamedTuple):
    """Per-episode DR sample."""
    friction: jnp.ndarray   # ()
    enc_bias: jnp.ndarray   # (nu,)
    com: jnp.ndarray        # (3,)
    kp: jnp.ndarray         # (nu,)
    delay: jnp.ndarray      # () 1.0: actions one step late


def off(dr):
    """The same G1DR with every term off."""
    import dataclasses
    return dataclasses.replace(dr, **{n: "off" for n in DR_NAMES})


def sample_episode(key, dr, nu):
    """The per-episode values of the switched-on terms (the nominal values of the others)."""
    k = jax.random.split(key, 5)
    return Episode(
        friction=sample_friction(k[0], dr.friction_range) if dr.friction == "on" else jnp.float32(1.0),
        enc_bias=sample_enc_bias(k[1], dr.enc_bias_range, nu) if dr.enc_bias == "on" else jnp.zeros(nu),
        com=sample_com(k[2], dr.com_range) if dr.com == "on" else jnp.zeros(3),
        kp=sample_kp_scale(k[3], dr.kp_range, nu) if dr.kp_scale == "on" else jnp.ones(nu),
        delay=sample_delay(k[4], dr.delay_prob) if dr.action_delay == "on" else jnp.float32(0.0))
