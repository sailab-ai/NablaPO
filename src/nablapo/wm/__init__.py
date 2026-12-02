"""The WM mode: world models fit online (wm.models) and where the learner uses them (core.wm)."""

from dataclasses import dataclass

from ..config.schema import group, opt


@dataclass(frozen=True)
class PreExamConfig:
    every: int = opt(0, "> 0: every this many updates (once the exam scheduler is active, or from `start` without one) "
                        "clips play from their first frame through the world model with the evaluated (EMA) policy "
                        "and no noise; per clip the max danger ratio max_k (1 - margin_k / h_k) of the task's hazard "
                        "features and the first failure frame go to the exam scheduler; 0: off", min=0, bitwise=True)
    steps: int = opt(300, "steps per pre-exam play (a multiple of 50, or at most 50)", min=1, bitwise=True)
    rot: int = opt(8, "after every clip has a score: the clips with fused margin >= near plus the rotating slice "
                      "clip_id % rot == round % rot", min=1, bitwise=True)
    near: float = opt(0.3, "fused-margin threshold of the clips replayed every round", bitwise=True)
    s: float = opt(0.2, "standard deviation of a fresh pre-exam measurement in the exam scheduler's margin fusion",
                   min=0.0, bitwise=True)
    batch: int = opt(16384, "clips per pre-exam batch (memory only)", min=1)
    start: int = opt(0, "first update of the pre-exams when no exam scheduler is attached", min=0, bitwise=True)


@dataclass(frozen=True)
class WMConfig:
    mode: str = opt("off", "where a world model fit online replaces the simulator in the windows: off = simulator "
                           "forward and exact derivatives; backward = simulator forward with the model's derivatives; "
                           "both = windows through the model from replay states with a direct actor step; aux = "
                           "the model is fit on the collector replay but not used in the windows (the policy gets "
                           "exact derivatives only); it drives the pre-exams (wm.pre_exam) and the deployment stream "
                           "(sampler.stream)",
                    choices=("off", "backward", "both", "aux"), bitwise=True)
    arch: str = opt("it", "world-model architecture: it (structured residual model with running normalisers) or sm "
                          "(plain MLP with fixed scales)", choices=("it", "sm"), bitwise=True)
    hidden: tuple[int, ...] = opt((1024, 1024, 1024), "hidden widths of the world model", bitwise=True)
    lr: float = opt(4e-4, "world-model learning rate", min=0.0, bitwise=True)
    lr_const: bool = opt(False, "constant world-model learning rate (false: the learner's schedule)", bitwise=True)
    optimizer: str = opt("muon", "world-model optimizer: muon (on the hidden matrices, Adam 0.9 / 0.999 on the rest) "
                                 "or adam (0.9 / 0.999); global-norm clip 1", choices=("muon", "adam"), bitwise=True)
    muon_rms: float = opt(0.2, "RMS of the world model's Muon step", min=0.0, bitwise=True)
    batches: int = opt(5, "world-model optimizer steps per policy update", min=1, bitwise=True)
    batch: int = opt(2048, "replay windows per world-model step", min=1, bitwise=True)
    window: int = opt(8, "autoregressive steps of the world-model loss", min=1, bitwise=True)
    start: int = opt(0, "updates before the world model starts training", min=0, bitwise=True)
    use_after: int = opt(0, "updates before the world model enters the policy update (both: no policy step before; "
                            "backward: exact derivatives before)", min=0, bitwise=True)
    act_noise: float = opt(0.1, "both: action noise in the imagined windows (action units)", min=0.0, bitwise=True)
    mirror: float = opt(0.0, "share of each world-model batch replaced by its left-right mirror image (tasks with "
                             "TaskEnv.wm_mirror)", min=0.0, max=1.0, bitwise=True)
    survival_tau: tuple[float, ...] = opt((0.02, 0.04), "both: temperatures of the smooth survival (positions, angles)",
                                          bitwise=True)
    collect_warmup: int = opt(64, "collector steps before the first update", min=0, bitwise=True)
    every: int = opt(1, "world-model optimizer steps only on every this-many-th update", min=1, bitwise=True)
    precision: str = opt("fp32", "world-model matmuls: fp32, bf16 (bf16 operands, fp32 products) or bf16x (bf16 "
                                 "operands and products with fp32 accumulation, so the backward matmuls run in bf16 "
                                 "too)", choices=("fp32", "bf16", "bf16x"), bitwise=True)
    unroll: bool = opt(False, "unroll the world-model loss over its window steps (one fused program, the same "
                              "computation)")
    pre_exam: PreExamConfig = group(PreExamConfig, "pre-exams through the world model")
