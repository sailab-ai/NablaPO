"""The bench task (host side): builds the nablaengine.envs task and its TaskEnv."""

import numpy as np

from ... import __version__
from ..api import Built, SamplerSpace, Task, Term
from .config import BenchConfig
from .env import BenchEnv


class BenchTask(Task):
    name = "bench"
    Config = BenchConfig
    actor_family = "mlp"
    reward_terms = (Term("reward", help="the original task's reward"),)
    termination_terms = (Term("terminated", help="the original task's termination"),)
    dr_terms = ()

    def make_task(self):
        from nablaengine import envs
        c = self.cfg
        return envs.make(c.env, backend="jax", integrator=c.integrator or None, refine=c.refine or None,
                         iterations=c.iterations or None)

    def build(self, ctx):
        task = self.make_task()
        env = BenchEnv(task, self.cfg)
        rec = {"physics": {"backend": "engine", "engine": str(task.info.get("engine")) if isinstance(task.info, dict)
                           else None, "version": str(task.info.get("version")) if isinstance(task.info, dict) else None},
               "env": self.cfg.env, "obs_dim": task.obs_dim, "action_dim": task.nu}
        return Built(env=env, space=SamplerSpace("env", 0), record=rec, batch_sizes=tuple(ctx["batch_sizes"]))

    def eval_env(self, env):
        return env

    def evaluator(self, protocol, ctx):
        from .evaluate import BenchEvaluator
        return BenchEvaluator(self, protocol, ctx["actor_spec"])

    def make_env(self, lib=None, eval_mode=False):
        return BenchEnv(self.make_task(), self.cfg)

    def policy_spec(self, env):
        return {"task": {"name": self.name, "version": 1, "env": self.cfg.env},
                "control": {"dt": env.dt, "action_mode": "normalized",
                            "control_range": [np.asarray(env.lo).tolist(), np.asarray(env.hi).tolist()],
                            "episode_steps": env.time_limit, "output": self.cfg.squash},
                "library_version": __version__}
