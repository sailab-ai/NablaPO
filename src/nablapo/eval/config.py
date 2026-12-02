"""EvalConfig: the [eval] section (evaluation inside training) and the protocol files of configs/eval/."""

from dataclasses import dataclass

from ..config.schema import opt


@dataclass(frozen=True)
class EvalConfig:
    protocol: str = opt("", "evaluation protocol (a file of configs/eval/, by name or path); empty: no evaluation "
                            "inside training")
    extra_protocols: tuple[str, ...] = opt((), "further protocols evaluated at the same updates")
    every: int = opt(0, "updates between evaluations inside training (0: none)", min=0)
    dense_until: int = opt(0, "before this update, evaluate every dense_every updates instead", min=0)
    dense_every: int = opt(250, "updates between evaluations before dense_until", min=1)
    final_window: tuple[int, ...] = opt((), "(first, last) update: after training, the same job evaluates every light "
                                            "checkpoint in this range with the protocols (one compile; for protocols too "
                                            "costly to run inside training); empty: none")
    actor: str = opt("ema", "actor evaluated: ema (the Polyak average where the run keeps one, else the live actor) "
                            "or live", choices=("ema", "live"))
