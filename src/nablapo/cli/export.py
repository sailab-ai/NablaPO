"""nablapo-export-policy: write a release directory (actor.npz + policy_spec.json) from a run's light checkpoint.

  nablapo-export-policy RUN --out DIR [--update U]          # default: the newest light checkpoint
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path


def export(run, out, update=None):
    import jax
    import numpy as np

    from ..config import resolve
    from ..core import checkpoint
    from ..core.trainer import actor_spec_for
    from ..eval.runner import light_checkpoints
    from ..nets import actor as actor_net
    from ..policy.spec import build_spec, flat_params
    from ..tasks import registry
    run, out = Path(run), Path(out)
    cks = dict(light_checkpoints(run))
    if not cks:
        raise FileNotFoundError(f"no light checkpoints in {run / 'ckpt'}")
    u = update if update is not None else max(cks)
    cfg = resolve(run / "config.resolved.toml").config
    task = registry.get(cfg.task.family)(cfg.task)
    env = task.make_env(eval_mode=True)
    spec = actor_spec_for(env, cfg)
    arrays, meta = checkpoint.read(cks[u])
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "actor.npz", "wb") as f:
        np.savez(f, **flat_params(actor))
    digest = hashlib.sha256((out / "actor.npz").read_bytes()).hexdigest()
    pspec = build_spec(task, env, spec, {"weights_sha256": digest, "update": int(meta["update"]),
                                         "actor": meta.get("actor", "live")})
    (out / "policy_spec.json").write_text(json.dumps(pspec, indent=1) + "\n")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nablapo-export-policy", description="Export a policy release directory.")
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--update", type=int, default=None)
    a = ap.parse_args(argv)
    print(export(a.run, a.out, a.update))
    return 0


if __name__ == "__main__":
    sys.exit(main())
