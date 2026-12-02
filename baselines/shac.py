"""SHAC baseline (Xu et al. 2022, arXiv:2204.07137): the library learner with SHAC's settings, as configs of the
library (baselines/configs/shac*.toml): windows continued across updates, one Adam step on the actor's window
gradient, no action targets or per-sample clipping, the actor's inputs normalised by running statistics
(learner.actor.input_ema) and SHAC's exploding-gradient guard (learner.optim.halt_grad_norm). Runs are evaluated and
exported like any library run (nablapo-eval, nablapo-export-policy).

  python baselines/shac.py baselines/configs/shac.toml --out runs/shac_s0 [--set run.seed=1 ...]
"""

import sys

from nablapo.cli.train import main

if __name__ == "__main__":
    sys.exit(main())
