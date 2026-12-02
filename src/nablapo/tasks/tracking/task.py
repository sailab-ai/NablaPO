"""The tracking task (host side): builds the motion library, the TaskEnv and its physics, and writes the policy
specification."""

import dataclasses

import mujoco
import numpy as np

from ... import __version__
from ...data import menagerie_dir
from ..api import Built, DRTerm, SamplerSpace, Task, Term
from ..g1 import model as g1
from . import motion
from .config import TrackingConfig
from .env import BODIES, STD, TrackingEnv


def scene_path():
    p = menagerie_dir() / "unitree_g1" / "scene_mjx.xml"
    if not p.exists():
        raise FileNotFoundError(f"no Menagerie G1 at {p}: run scripts/setup_menagerie.sh and set $MENAGERIE_DIR")
    return p


class TrackingTask(Task):
    name = "tracking"
    Config = TrackingConfig
    actor_family = "enc_dec"
    reward_terms = tuple(Term(n, kernel="exp", std=s, weight=getattr(TrackingConfig().reward, n))
                         for n, s in STD.items()) + (
        Term("action_rate", kernel="l2", weight=TrackingConfig().reward.action_rate),
        Term("joint_limit", kernel="raw", weight=TrackingConfig().reward.joint_limit))
    termination_terms = (Term("height", help="|z_root - z_ref| > term_height"),
                         Term("tilt", help="|g_z - g_z,ref| > term_tilt"))
    dr_terms = (DRTerm("friction", site="episode", default=(0.3, 1.2), help="foot-floor friction"),
                DRTerm("enc_bias", site="episode", default=(-0.01, 0.01), help="joint-encoder bias (rad)"),
                DRTerm("com", site="episode", default=(0.025, 0.05, 0.05), help="torso CoM offset half-widths (m)"),
                DRTerm("obs_noise", site="obs", help="proprioception and anchor-orientation noise"),
                DRTerm("reset_noise", site="reset", help="reset-state perturbation"))

    def library(self):
        cfg = self.cfg
        d = motion.lafan1_dir(cfg.data_dir)
        names = motion.clip_names(d) if tuple(cfg.clips) == ("all",) else list(cfg.clips)
        if not names:
            raise FileNotFoundError(f"no clips in {d}")
        ref_model = mujoco.MjModel.from_xml_path(str(scene_path()))
        return motion.load_lafan1(d, names, ref_model, BODIES)

    def make_env(self, lib=None, eval_mode=False):
        """A TrackingEnv; eval_mode: every DR term and noise off (the evaluation setting)."""
        cfg = self.cfg
        if eval_mode:
            off = {f.name: "off" for f in dataclasses.fields(cfg.dr) if not f.name.endswith("_range")}
            cfg = dataclasses.replace(cfg, dr=dataclasses.replace(cfg.dr, **off))
        return TrackingEnv(lib if lib is not None else self.library(), cfg, scene_path())

    def eval_env(self, env):
        """The same env (tables and physics shared) with every DR term and noise off."""
        import copy
        off = {f.name: "off" for f in dataclasses.fields(env.cfg.dr) if not f.name.endswith("_range")}
        e = copy.copy(env)
        e.cfg = dataclasses.replace(env.cfg, dr=dataclasses.replace(env.cfg.dr, **off))
        return e

    def attach_physics(self, env, sizes, train=True):
        cfg = self.cfg
        if cfg.physics == "engine" and train:
            from ...physics import engine
            env.physics = engine.make(env.m, sizes, env.foot_pairs, env.torso_id, normal=cfg.engine_normal,
                                      clamp_kv=cfg.engine_clamp_kv, engine=cfg.engine)
            return {"backend": "engine", **engine.info(env.physics[sizes[0]])}
        from ...physics import warp_backend
        env.physics = warp_backend.make(env.m, sizes, env.foot_pairs, env.torso_id, train=train,
                                        adj_normal=cfg.warp_adj_normal, adj_parallel=cfg.warp_adj_parallel,
                                        ift_solve=cfg.warp_ift_solve)
        return {"backend": "warp"}

    def build(self, ctx):
        lib = self.library()
        env = self.make_env(lib)
        sizes = tuple(sorted(set(ctx["batch_sizes"])))
        rec = self.attach_physics(env, sizes, train=True)
        bin_size = max(1, int(round(self.cfg.bin_seconds / env.dt)))
        space = SamplerSpace("library", env.n_frames, clip_starts=env.starts, clip_lengths=env.lengths,
                             bin_size=bin_size, valid=env.valid)
        record = {"physics": rec, "clips": len(lib.names), "frames": env.n_frames, "data_sha256": lib.source}
        remat = diag = None
        if self.cfg.physics == "engine":
            from ...physics import engine
            remat, diag = engine.remat_policy(), engine.diagnostics
        return Built(env=env, space=space, record=record, batch_sizes=sizes, remat_policy=remat, diagnostics=diag)

    def evaluator(self, protocol, ctx):
        """The tracking evaluator of a protocol (configs/eval/), on the library of ctx["lib"] when given."""
        from .evaluate import TrackingEvaluator
        return TrackingEvaluator(self, protocol, ctx["actor_spec"], ctx.get("lib"))

    def policy_spec(self, env):
        m = env.m
        return {
            "task": {"name": self.name, "version": 1},
            "robot": {"model": g1.MODEL_ID, "joint_names": g1.joint_names(m), "kp": np.asarray(env.kp).tolist(),
                      "kd": (-np.asarray(m.actuator_biasprm[:, 2])).tolist(), "effort_limit": env.effort.tolist(),
                      "default_pose": np.asarray(env.q0).tolist()},
            "control": {"dt": env.dt, "action_mode": "residual" if self.cfg.residual_action else "absolute",
                        "action_origin": np.asarray(env.action_origin).tolist(),
                        "action_scale": np.asarray(env.action_scale).tolist(),
                        "control_range": [np.asarray(env.ctrl_lo).tolist(), np.asarray(env.ctrl_hi).tolist()]},
            "library_version": __version__,
        }
