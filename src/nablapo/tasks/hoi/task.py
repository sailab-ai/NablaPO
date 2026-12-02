"""The hoi task (host side): loads the reference clips, builds the HoiEnv and its engine step, the evaluator and the
policy specification."""

import copy
import dataclasses

import numpy as np

from ... import __version__
from ..api import Built, DRTerm, SamplerSpace, Task, Term
from ..g1 import model as g1
from ..tracking.env import STD
from ..tracking.task import scene_path
from . import motion
from .config import HoiConfig
from .env import TRACK, HoiEnv


class HoiTask(Task):
    name = "hoi"
    Config = HoiConfig
    actor_family = "enc_dec"
    # the weights (and the object length scale) have no code default: task.reward.<name> of the config
    reward_terms = tuple(Term(n, kernel="exp", std=STD[n]) for n in TRACK) + (
        Term("action_rate", kernel="l2"),
        Term("joint_limit", kernel="raw"),
        Term("contact", kernel="raw", help="contact matching against the reference labels"),
        Term("object_pos", kernel="exp", help="std: task.reward.object_pos_std"),
        Term("object_ori", kernel="raw", help="kernel: task.reward.object_ori_kernel"))
    termination_terms = (Term("height", help="|z_root - z_ref| > termination.height"),
                         Term("tilt", help="|g_z - g_z,ref| > termination.tilt"),
                         Term("object_pos", help="object position error > termination.object_pos"),
                         Term("object_tilt", help="object tilt > termination.object_tilt_deg"),
                         Term("contact_absence", help="required contacts missing for termination.contact_absence "
                                                      "steps"))
    dr_terms = (DRTerm("reset_noise", site="reset", help="start-state perturbation"),
                DRTerm("obs_noise", site="obs", help="proprioception noise"))

    def library(self):
        c = self.cfg
        d = motion.omniretarget_dir(c.data_dir)
        return motion.load_omniretarget(d, list(c.clips), g1.DT)

    def make_env(self, lib=None, eval_mode=False):
        cfg = self.cfg
        if eval_mode:
            cfg = dataclasses.replace(cfg, dr=dataclasses.replace(cfg.dr, reset_noise="off", obs_noise="off"))
        return HoiEnv(lib if lib is not None else self.library(), cfg, scene_path())

    def eval_env(self, env):
        """The same env (tables and engine step shared) with the training noise off."""
        e = copy.copy(env)
        e.cfg = dataclasses.replace(env.cfg, dr=dataclasses.replace(env.cfg.dr, reset_noise="off", obs_noise="off"))
        return e

    def check_starts(self, env, n=8):
        """Raise if the start sampler returns object geometry other than the scene's (the physics box, the reference
        labels and the start frames are built from the scene's object), on n start frames with and without noise."""
        import jax
        import jax.numpy as jnp
        e = env.bind(env.tables())
        frames = jnp.asarray(np.nonzero(env.valid)[0][np.linspace(0, int(env.valid.sum()) - 1, n).astype(int)])
        keys = jax.random.split(jax.random.PRNGKey(0), n)
        for noise in (False, True):
            obj = jax.vmap(lambda k, f: env.start_fn(e, k, f, noise)[2])(keys, frames)
            for name, a, b in zip(obj._fields, obj, env.obj0):
                a, b = np.asarray(a), np.asarray(b)[None]
                if a.shape != (n,) + b.shape[1:] or not np.allclose(a, b, rtol=0.0, atol=1e-6):
                    raise ValueError(f"start sampler {self.cfg.start!r} returns object {name} other than the scene's; "
                                     "per-world object geometry in the physics, labels and start frames is not "
                                     "supported")

    def build(self, ctx):
        lib = self.library()
        env = self.make_env(lib)
        self.check_starts(env)
        rec = env.attach_physics()
        if self.cfg.contact_starts.enabled:
            env.contact_start_frames()
        self._env = env
        bin_size = max(1, int(round(self.cfg.bin_seconds / env.dt)))
        space = SamplerSpace("library", env.n_frames, clip_starts=env.starts, clip_lengths=env.lengths,
                             bin_size=bin_size, valid=env.valid)
        record = {"physics": rec, "clips": len(lib.names), "frames": env.n_frames, "data_sha256": lib.source,
                  "start_frames": int(np.sum(env.valid)), "start_stats": env.start_stats, "start_share": env.pool_share, "pairs": env.n_pairs,
                  "obs": {"actor": list(self.cfg.obs.actor), "goal": list(self.cfg.obs.goal),
                          "critic": list(self.cfg.obs.critic)}}
        from ...physics import engine
        return Built(env=env, space=space, record=record, batch_sizes=tuple(sorted(set(ctx["batch_sizes"]))),
                     remat_policy=engine.remat_policy(), diagnostics=engine.diagnostics)

    def evaluator(self, protocol, ctx):
        from .evaluate import HoiEvaluator
        env = getattr(self, "_env", None)
        if env is None:
            env = self.make_env(ctx.get("lib"), eval_mode=True)
            env.attach_physics()
        return HoiEvaluator(self, protocol, ctx["actor_spec"], env)

    def policy_spec(self, env):
        return {
            "task": {"name": self.name, "version": 1},
            "robot": {"model": g1.MODEL_ID, "joint_names": g1.joint_names(env.m), "kp": np.asarray(env.kp).tolist(),
                      "kd": np.asarray(env.kd).tolist(), "effort_limit": np.asarray(env.effort).tolist(),
                      "default_pose": np.asarray(env.q0).tolist()},
            "control": {"dt": env.dt, "action_mode": "residual" if self.cfg.residual_action else "absolute",
                        "action_origin": np.asarray(env.action_origin).tolist(),
                        "action_scale": np.asarray(env.action_scale).tolist(),
                        "control_range": [np.asarray(env.ctrl_lo).tolist(), np.asarray(env.ctrl_hi).tolist()]},
            "library_version": __version__,
        }
