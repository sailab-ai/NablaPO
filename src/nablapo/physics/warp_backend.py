"""MuJoCo Warp backend (the patched tree with its analytic adjoint, scripts/setup_mujoco_warp.sh)."""

import mujoco
import numpy as np


def make(model, sizes, dr_pairs, dr_body, train=True, adj_normal=0, adj_parallel=0, ift_solve=0):
    """{batch size: physics.warp.WarpPhysics}. train: the training setting (64 contacts and 192 constraint rows per
    world, reverse-mode RNE VJP in the adjoint, warm-started recompute, sensors disabled) with the backward switches of
    patches/mujoco_warp; otherwise the forward-only evaluation setting (capacity from MJX's padding, no backward
    buffers)."""
    from . import mjw_options
    mjw_options.configure(False, adj_normal, 1e-3, adj_parallel, 0.0, ift_solve)
    from .warp import WarpPhysics
    fast = {"forward_only": True}
    if train:
        fast = dict(nconmax=64, njmax=192, rne_vjp=True, warm_recompute=True)
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
    return {b: WarpPhysics(model, b, np.asarray(dr_pairs), dr_body, **fast) for b in sizes}
