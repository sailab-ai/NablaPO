"""SamplerConfig: the [sampler] section."""

from dataclasses import dataclass

from ..config.schema import group, opt


@dataclass(frozen=True)
class ExamConfig:
    frac: tuple[float, ...] = opt((), "exams (F0, F1, START, RAMP): from update START the first round(f x collector "
                                      "envs) collector columns play whole clips from their first frame to the clip end "
                                      "(no time limit; their episode counter is clamped below it), f rising linearly "
                                      "from F0 to F1 over RAMP updates; a per-clip exam table (margin = the episode's "
                                      "max danger ratio, failure frame) drives the exam clip choice and the frontier "
                                      "practice. Needs the data collector and sampler.draw = bins. Empty: off",
                                  bitwise=True)
    mix: tuple[float, ...] = opt((0.6, 0.2), "exam clip sources (P, Q): P by margin priority, Q by training failure "
                                             "(the reset sampler's weight of the clip's hardest bin), the rest "
                                             "uniform", bitwise=True)
    every: int = opt(50, "updates between refreshes of the exam clip queue and the frontier masses", min=1,
                     bitwise=True)
    queue: int = opt(8192, "exam clips per queue refresh", min=1, bitwise=True)
    s0: float = opt(0.15, "margin noise of one exam (the priority's standard deviation at age 0)", min=0.0,
                    bitwise=True)
    v: float = opt(5e-5, "margin drift variance per update of the priority's standard deviation", min=0.0,
                   bitwise=True)
    frontier_share: float = opt(0.0, "frontier practice: this share of the reset mass (non-exam collector resets and "
                                     "in-window resets) goes to the clips whose last exam failed: equal mass per "
                                     "clip, uniform over its frames from frontier_win before the failure to the clip "
                                     "end (bin level). 0: off", min=0.0, max=1.0, bitwise=True)
    frontier_win: int = opt(50, "frames before an exam failure where the frontier starts", min=0, bitwise=True)


@dataclass(frozen=True)
class StreamConfig:
    envs: int = opt(0, "> 0: deployment stream: this many worlds play clips from their first frame (clip probability "
                       "proportional to 1 / length) through the world model (wm.mode != off) with the evaluated (EMA) "
                       "policy and no noise, restarting at a fall or a clip end; 0: off", min=0, bitwise=True)
    share: float = opt(0.25, "the last share of the window starts taken from stream worlds that have a whole window "
                             "left in their clip", min=0.0, max=1.0, bitwise=True)
    start: int = opt(0, "update from which the stream runs and feeds window starts (after its burn-in)", min=0,
                     bitwise=True)
    steps: int = opt(2, "stream steps per update", min=1, bitwise=True)
    burn: int = opt(300, "advances of `steps` steps when the stream starts, before it feeds window starts", min=0,
                    bitwise=True)


@dataclass(frozen=True)
class SamplerConfig:
    reset: str = opt("uniform", "reset sampler: uniform over the reset space, or std = return-weighted bins (a mix of "
                                "uniform, softmax(-temperature x G_b / G_max) of the bins' running discounted return "
                                "G_b, and the bins' slowly moving past weights)", choices=("uniform", "std"),
                     bitwise=True)
    draw: str = opt("frames", "how resets are drawn from the reset distribution: frames = one categorical draw over "
                              "all frames (a float32 cumulative sum: biased beyond ~1M frames), bins = exact two-level "
                              "draw (block of 1024 bins, bin, then uniformly one valid frame of the bin); "
                              "evaluation-guided focus and frontier masses enter at bin level", choices=("frames", "bins"),
                    bitwise=True)
    hard_floor_q: float = opt(0.0, "std: floor each bin's running return at its q-quantile over the bins with valid "
                                   "frames before the softmax (return softmax and past weights), so a few far-tail "
                                   "bins cannot take all the mass. 0: off", min=0.0, max=1.0, bitwise=True)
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
    probe_reprobe: float = opt(0.0, "> 0: failure-set mode of the evaluation-guided probes (large libraries): the "
                                     "probe starts that fell form a set; each sweep re-probes up to this share of the "
                                     "probes from it (a start that survives leaves the set, one that falls again keeps "
                                     "its new fall frame) and spends the rest on new tiles in a fixed random order; the "
                                     "fall counts are recomputed from the set every sweep (no probe_decay). 0: off",
                               min=0.0, max=1.0, bitwise=True)
    exams: ExamConfig = group(ExamConfig, "exams and frontier practice")
    start_exam_share: float = opt(-1.0, "with sampler.exams: once exams run, a window start is drawn from the replay "
                                        "entries of the exam columns with this probability, else from the other "
                                        "columns. < 0: off (uniform over the replay)", min=-1.0, max=1.0,
                                  bitwise=True)
    start: str = opt("uniform", "window start source: uniform over the filled replay of the data collector "
                                "(learner.collector.replay_steps > 0), or continue = each window starts where the "
                                "previous one ended (no collector)", choices=("uniform", "continue"), bitwise=True)
    env_reset_every: int = opt(16, "tasks that reset themselves: updates between refreshes of the pool of reset states",
                               min=1, bitwise=True)
    collector_noise: str = opt("constant", "collector noise schedule: constant at learner.collector.noise",
                               choices=("constant",), bitwise=True)
    stream: StreamConfig = group(StreamConfig, "deployment stream of window starts")
