"""SamplerConfig: the [sampler] section."""

from dataclasses import dataclass

from ..config.schema import opt


@dataclass(frozen=True)
class SamplerConfig:
    reset: str = opt("uniform", "reset sampler: uniform over the reset space, or std = return-weighted bins (a mix of "
                                "uniform, softmax(-temperature x G_b / G_max) of the bins' running discounted return "
                                "G_b, and the bins' slowly moving past weights)", choices=("uniform", "std"),
                     bitwise=True)
    uniform_over: str = opt("frames", "the uniform part of the reset distribution over library spaces: over valid "
                                      "frames, or over bins", choices=("frames", "bins"), bitwise=True)
    mix: tuple[float, ...] = opt((0.5, 0.4, 0.1), "std: weights of (uniform, return softmax, past weights)",
                                 bitwise=True)
    temperature: float = opt(25.0, "std: softmax temperature on the normalised bin return", min=0.0, bitwise=True)
    stat_rate: float = opt(0.1, "std: update rate of a bin's running return per update in which it is visited",
                           min=0.0, max=1.0, bitwise=True)
    past_rate: float = opt(0.005, "std: update rate of the bins' past weights", min=0.0, max=1.0, bitwise=True)
    probe_share: float = opt(0.0, "> 0: evaluation-guided resets: this share of the reset probability goes to the bins "
                                   "before the falls of deterministic probe rollouts of the evaluated policy (0: off)",
                             min=0.0, max=1.0, bitwise=True)
    probe_every: int = opt(150, "updates between probe sweeps", min=1, bitwise=True)
    probe_start: int = opt(300, "update of the first probe sweep", min=0, bitwise=True)
    probe_tile: int = opt(300, "probe starts tile every clip this many frames apart; each probe runs tile + lead frames",
                          min=1, bitwise=True)
    probe_lead: tuple[int, ...] = opt((200, 450), "(min, max) frames a probe starts before its tile (uniform)",
                                      bitwise=True)
    probe_window: int = opt(10, "bins before a probe's fall that receive its count", min=1, bitwise=True)
    probe_decay: float = opt(0.7, "decay of the bins' fall counts per sweep", min=0.0, max=1.0, bitwise=True)
    start: str = opt("uniform", "window start source: uniform over the filled replay of the data collector "
                                "(learner.collector.replay_steps > 0), or continue = each window starts where the "
                                "previous one ended (no collector)", choices=("uniform", "continue"), bitwise=True)
    env_reset_every: int = opt(16, "tasks that reset themselves: updates between refreshes of the pool of reset states",
                               min=1, bitwise=True)
    collector_noise: str = opt("constant", "collector noise schedule: constant at learner.collector.noise",
                               choices=("constant",), bitwise=True)
