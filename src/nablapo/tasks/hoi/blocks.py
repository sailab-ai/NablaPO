"""Observation blocks of the hoi family: named parts of the actor, goal and critic inputs that a config composes
(task.obs.actor, task.obs.goal, task.obs.critic).

A block is a function of a batch of task states (and the env bound to its tables) returning (B, dim) features. The
built-in blocks are below; other packages add blocks with register_block (an unknown name in a config is an error at
build time). No block is required: a config without the object or reference blocks builds an actor without them.
"""

from dataclasses import dataclass
from typing import Callable

import jax.numpy as jnp

from .geometry import ang_sq


@dataclass(frozen=True)
class Block:
    """dim(env) -> int; fn(env, states) -> (B, dim); help: what the features are, their frame and unit."""
    dim: Callable
    fn: Callable
    help: str = ""


_BLOCKS = {}


def register_block(name, block):
    """Register an observation block under `name` (a name may be registered once)."""
    if name in _BLOCKS:
        raise ValueError(f"observation block {name!r} is already registered")
    _BLOCKS[name] = block


def get_block(name):
    if name not in _BLOCKS:
        raise KeyError(f"unknown observation block {name!r}; registered: {sorted(_BLOCKS)}")
    return _BLOCKS[name]


def names():
    return sorted(_BLOCKS)


def _anchor(env, s):
    a = s.aux
    k = env.k_anc
    return a["pos"][:, k], jnp.swapaxes(a["R"][:, k], -1, -2)


def object_pose(env, s):
    pa, RaT = _anchor(env, s)
    Rrel = RaT @ s.aux["Ro"]
    return jnp.concatenate([jnp.einsum("bij,bj->bi", RaT, s.aux["po"] - pa), Rrel[:, :, 0], Rrel[:, :, 1]], -1)


def object_vel(env, s):
    _, RaT = _anchor(env, s)
    qv = s.qvel
    return jnp.concatenate([jnp.einsum("bij,bj->bi", RaT, qv[:, env.da:env.da + 3]),
                            jnp.einsum("bij,bj->bi", RaT, s.aux["wo"])], -1)


def contact_dist(env, s):
    return jnp.clip(env.contact_features(s)["dist"], -0.05, 0.3)


def object_force(env, s):
    return (jnp.sum(jnp.where(env.force_mask, s.force, 0.0), -1) / 100.0)[:, None]


def ref_frames(env, s):
    B = s.index.shape[0]
    fi = env.future(s.index, tuple(range(env.FUT)))
    return env.goal_feat[fi].reshape(B, -1)


def anchor_ori(env, s):
    _, RaT = _anchor(env, s)
    ao = RaT @ env.rb_R[s.index, env.k_anc]
    return jnp.concatenate([ao[:, :, 0], ao[:, :, 1]], -1)


def ref_object(env, s):
    B = s.index.shape[0]
    pa, RaT = _anchor(env, s)
    fb = env.future(s.index, env.OBJ_FUT)
    rp = jnp.einsum("bij,bkj->bki", RaT, env.ref_qpos[fb][..., env.qa:env.qa + 3] - pa[:, None])
    rR = jnp.einsum("bij,bkjl->bkil", RaT, env.ref_objR[fb])
    return jnp.concatenate([rp, rR[..., 0], rR[..., 1]], -1).reshape(B, -1)


def ref_contacts(env, s):
    B = s.index.shape[0]
    return env.labels[env.future(s.index, env.LAB_FUT)].reshape(B, -1)


def task_state(env, s):
    q, v, a, f = s.qpos, s.qvel, s.aux, s.index
    Rp = a["Rp"]
    yaw = jnp.arctan2(Rp[:, 1, 0], Rp[:, 0, 0])
    c, sn = jnp.cos(yaw), jnp.sin(yaw)
    vh = jnp.stack([c * v[:, 0] + sn * v[:, 1], -sn * v[:, 0] + c * v[:, 1], v[:, 2]], -1)
    absence = max(env.cfg.termination.contact_absence, 1)
    return jnp.concatenate([s.touch.astype(jnp.float32), (q[:, 2] - env.ref_qpos[f, 2])[:, None], vh,
                            a["po"] - env.ref_qpos[f, env.qa:env.qa + 3], ang_sq(a["Ro"], env.ref_objR[f])[:, None],
                            (s.miss / absence)[:, None], (f / env.n_frames)[:, None].astype(jnp.float32)], -1)


for _n, _b in {
    "object_pose": Block(lambda e: 9, object_pose, "object position and the first two columns of its rotation in the "
                                                   "robot anchor frame (m)"),
    "object_vel": Block(lambda e: 6, object_vel, "object linear and angular velocity in the robot anchor frame (m/s, "
                                                 "rad/s)"),
    "contact_dist": Block(lambda e: e.n_pairs, contact_dist, "signed distance of each contact-feature pair, clipped "
                                                             "to [-0.05, 0.3] m"),
    "object_force": Block(lambda e: 1, object_force, "summed normal force between the task.contact.force_geoms and "
                                                     "the object in the last step / 100 N"),
    "ref_frames": Block(lambda e: e.FUT * 68, ref_frames, "next 10 reference frames: joint angles - q0, joint "
                                                          "velocities x 0.2, gravity in the root frame, root angular "
                                                          "velocity x 0.5, heading-frame root velocity, root height"),
    "anchor_ori": Block(lambda e: 6, anchor_ori, "first two columns of the reference anchor orientation in the robot "
                                                 "anchor frame"),
    "ref_object": Block(lambda e: 9 * len(e.OBJ_FUT), ref_object, "reference object pose (position, two rotation "
                                                                  "columns) at frames +0, 2, 4, 8, 16 in the robot "
                                                                  "anchor frame"),
    "ref_contacts": Block(lambda e: e.n_pairs * len(e.LAB_FUT), ref_contacts, "reference contact labels of the "
                                                                              "contact-feature pairs at frames +0, 2, "
                                                                              "4, 8, 16"),
    "task_state": Block(lambda e: 12, task_state, "robot-object and object-floor contact flags, root height error, "
                                                  "heading-frame root velocity, object position error, object "
                                                  "orientation error, contact-absence count share, clip phase"),
}.items():
    register_block(_n, _b)
