"""Simulator backends behind one step contract: a batched step

  step(qpos, qvel, warm, ctrl, *dr) -> next state arrays

that is differentiable (a custom VJP) where the backend provides derivatives. Backends: NablaEngine (engine.py) and
the patched MuJoCo Warp with its analytic adjoint (warp.py). MuJoCo Warp reads its backward switches at import, so
warp.py is imported only after mjw_options.configure()."""
