# GPU verification

`python verify/run.py [--out REPORT.json] [--only NAME ...] [--list]` runs the checks of `verify/checks.py` and writes
one JSON report with provenance (see the docstring of `verify/run.py`).

| Check | What | Needs |
|---|---|---|
| `gpu_available` | a CUDA device is visible to JAX | |
| `policy_loader` | the exported release of a run (NumPy loader) equals the JAX actor | `$NABLAPO_VERIFY_RUN` |
| `terrain` | engine height rays against the terrain source, finite steps and window gradients | Menagerie G1, NablaEngine |
| `train_smoke` | a few updates (`$NABLAPO_VERIFY_UPDATES`, default 3) of every demo and bench config through `nablapo-train`: compiles, writes its record and a checkpoint, finite losses | `$LAFAN1_G1_DIR`, `$OMNIRETARGET_DIR`, `$DEXHAND_DIR` for the LAFAN1, HOI and dexhand configs |

`$NABLAPO_VERIFY_CONFIGS` restricts `train_smoke` to some configs (paths relative to `configs/`).

## Bitwise comparisons of training runs

Training on the GPU is not bitwise reproducible from run to run by default: two runs of the tracking demo with the
same seed and code differ from the first log record after update 0 (the bench default happens to be reproducible).
Bitwise comparisons of two code versions (for example, a branch against the integration branch) therefore run both
with XLA's deterministic GPU ops:

    XLA_FLAGS="--xla_gpu_deterministic_ops=true --xla_gpu_exclude_nondeterministic_ops=true"

With these flags, two tracking-demo runs of the same code give identical log records and checkpoints, so a difference
between two code versions is a real change. Compare every log field except timings and memory, every checkpoint
array, and the checkpoint metadata except `wall_s`, on the same GPU type.
