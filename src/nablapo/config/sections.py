"""Config sections that are not owned by a subsystem: [run]."""

from dataclasses import dataclass

from .schema import opt


@dataclass(frozen=True)
class RunConfig:
    seed: int = opt(0, "random seed of initialisation, environments and sampling", min=0, bitwise=True)
    updates: int = opt(400000, "budget in policy updates", min=0)
    hours: float = opt(0.0, "budget in training wall clock (hours; start-up compilation excluded); 0: none", min=0.0)
    out: str = opt("", "output directory (set on the command line with --out)")
    log_every: int = opt(10, "updates between log records", min=1)
    ckpt_every: int = opt(250, "updates between light checkpoints (the actor read by evaluation and export)", min=1)
    full_ckpt_every: int = opt(1000, "updates between full checkpoints (everything resume needs); the newest is kept",
                               min=1)
    mem_log: bool = opt(False, "log device-memory snapshots (JAX allocator, the process's device memory, Warp's pool) "
                               "at the run's phases (after compilation, pre-exams, stream start, probes, evaluation) to the log and "
                               "log.jsonl")
