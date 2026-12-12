"""The dexhand task (host side): loads the clip's scene and reference, builds the DexhandEnv and its engine step, the
evaluator and the policy specification."""

import copy
import dataclasses

import numpy as np

from ... import __version__
from ..api import Built, DRTerm, SamplerSpace, Task, Term
from . import reference
from .config import DexhandConfig
from .env import DexhandEnv


class DexhandTask(Task):
    name = "dexhand"
    Config = DexhandConfig
    actor_family = "mlp"
    reward_terms = tuple(Term(n, kernel="exp", help=f"std: task.reward.{n}_std")
                         for n in ("keypoint", "finger", "palm_ori", "object_pos", "object_ori")) + (
        Term("action_rate", kernel="l2"),
        Term("target_rate", kernel="l2", help="change of the position targets over the kernel widths"))
    termination_terms = (Term("object_pos", help="object position error > termination.object_pos"),
                         Term("palm", help="palm site position error > termination.palm"))
    dr_terms = (DRTerm("reset_noise", site="reset", help="start-state perturbation (task.reset)"),)
    # the family's defaults for core keys: the policy network. The episode ends at the clip's last frame (the env's
    # truncation); learner.window.max_episode_steps is the core's time limit, checked against the clip in build()
    defaults = {"learner.actor.hidden": (1024, 512, 256), "learner.actor.input_norm": True}

    def clip_dir(self):
        return reference.clip_dir(self.cfg.data_dir, self.cfg.clip)

    def make_env(self, eval_mode=False):
        cfg = self.cfg
        if eval_mode:
            cfg = dataclasses.replace(cfg, reset=dataclasses.replace(cfg.reset, noise="off"))
        return DexhandEnv(cfg, self.clip_dir())

    def eval_env(self, env):
        """The same env (tables and engine step shared) with the start perturbation off."""
        e = copy.copy(env)
        e.cfg = dataclasses.replace(env.cfg, reset=dataclasses.replace(env.cfg.reset, noise="off"))
        return e

    def check_episode_limit(self, env, limit):
        """Raise if the time limit `limit` (learner.window.max_episode_steps) ends every training episode before the
        clip's last frame: an episode from the latest start frame needs `steps` steps to reach it."""
        steps = env.last - int(np.nonzero(env.valid)[0].max())
        if limit < steps:
            raise ValueError(f"learner.window.max_episode_steps = {limit} ends every episode before the last frame of "
                             f"clip {self.cfg.clip!r} ({env.n_frames} frames, start frames "
                             f"{self.cfg.reset.frames!r}): set it to at least {steps}")

    def build(self, ctx):
        env = self.make_env()
        if "max_episode_steps" in ctx:
            self.check_episode_limit(env, int(ctx["max_episode_steps"]))
        rec = env.attach_physics()
        self._env = env
        n = env.n_frames
        bin_size = max(1, int(round(self.cfg.bin_seconds / env.dt)))
        space = SamplerSpace("library", n, clip_starts=np.array([0]), clip_lengths=np.array([n]), bin_size=bin_size,
                             valid=env.valid)
        record = {"physics": rec, "clips": 1, "frames": n, "clip": self.cfg.clip, "data_sha256": env.ref.source,
                  "start_frames": int(env.valid.sum()),
                  "scene": {"nq": int(env.m.nq), "nv": int(env.m.nv), "nu": int(env.m.nu), "npair": int(env.m.npair),
                            "notes": env.scene.notes}}
        from ...physics import engine
        return Built(env=env, space=space, record=record, batch_sizes=tuple(sorted(set(ctx["batch_sizes"]))),
                     remat_policy=engine.remat_policy(), diagnostics=engine.diagnostics)

    def evaluator(self, protocol, ctx):
        from .evaluate import DexhandEvaluator
        env = getattr(self, "_env", None)
        if env is None:
            env = self.make_env(eval_mode=True)
            env.attach_physics()
        return DexhandEvaluator(self, protocol, ctx["actor_spec"], env)

    def policy_spec(self, env):
        m = env.mc
        joints = [m.joint(int(m.actuator_trnid[a, 0])).name for a in range(m.nu)]
        return {"task": {"name": self.name, "version": 1, "clip": self.cfg.clip},
                "robot": {"joint_names": joints},
                "control": {"dt": env.dt, "action_mode": "residual", "squash": self.cfg.squash,
                            "action_scale": np.asarray(env.scale).tolist(),
                            "control_range": [np.asarray(env.q_lo).tolist(), np.asarray(env.q_hi).tolist()]},
                "library_version": __version__}
