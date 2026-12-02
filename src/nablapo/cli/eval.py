"""nablapo-eval: evaluate a run's light checkpoints with an evaluation protocol.

  nablapo-eval RUN [--protocol NAME_OR_PATH] [--updates U ...] [--out FILE]

Default protocol: the run's [eval] protocol; default checkpoints: every light checkpoint of the first hour of
training, every 1000 updates, and the last one. Results are merged into FILE (default RUN/eval_<protocol>.json).
"""

import argparse
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nablapo-eval", description="Evaluate a run's checkpoints.")
    ap.add_argument("run")
    ap.add_argument("--protocol", default=None)
    ap.add_argument("--updates", type=int, nargs="+", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    from ..config import resolve
    from ..eval.runner import evaluate_run
    proto = args.protocol or resolve(Path(args.run) / "config.resolved.toml").config.eval.protocol
    if not proto:
        ap.error("no protocol: the run has no [eval] protocol; pass --protocol")
    evaluate_run(args.run, proto, args.updates, args.out, log=lambda s: print(s, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
