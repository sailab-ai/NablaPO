"""BenchConfig: the [task] section of the bench family."""

from dataclasses import dataclass

from ...config.schema import opt


@dataclass(frozen=True)
class BenchConfig:
    family: str = opt("bench", "task family", choices=("bench",))
    env: str = opt("cheetah-run", "nablaengine.envs task name: a DeepMind Control Suite task (domain-task, e.g. "
                                  "cheetah-run, cartpole-swingup_sparse) or a Brax task (brax-ant, brax-halfcheetah, "
                                  "brax-hopper, brax-walker2d)", bitwise=True)
    integrator: str = opt("", "envs.make integrator override (empty: the original's)", bitwise=True)
    refine: int = opt(0, "engine substeps per original physics step (0: the task's default)", min=0, bitwise=True)
    iterations: int = opt(0, "Newton iterations of the engine solver (0: the original's)", min=0, bitwise=True)
    squash: str = opt("clip", "policy output: clip = the raw output, clamped to [-1, 1] before the step; tanh = "
                              "tanh-bounded", choices=("clip", "tanh"), bitwise=True)
    clamp_grad: str = opt("ste", "gradient through the action clamp: none (zero outside [-1, 1]), ste (the boundary "
                                 "gradient passed unchanged), exp (decayed by exp(-(|a| - 1) / clamp_tau))",
                          choices=("none", "ste", "exp"), bitwise=True)
    clamp_tau: float = opt(0.3, "clamp_grad exp: decay length in policy units", min=1e-6, bitwise=True)
