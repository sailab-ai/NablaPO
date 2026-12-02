"""The WM mode: world models fit online (wm.models) and where the learner uses them (core.wm)."""

from dataclasses import dataclass

from ..config.schema import opt


@dataclass(frozen=True)
class WMConfig:
    mode: str = opt("off", "where a world model fit online replaces the simulator in the windows: off = simulator "
                           "forward and exact derivatives; backward = simulator forward with the model's derivatives; "
                           "both = windows through the model from replay states with a direct actor step",
                    choices=("off", "backward", "both"), bitwise=True)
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
