"""NablaEngine backend: the fused differentiable engine (installed separately, the `engine` extra)."""

import mujoco
import numpy as np


def select(model, engine):
    """Route `model` to NablaEngine's forest or tree engine (NablaEngine >= 1.0; earlier releases have only the tree
    engine, which "tree" then accepts)."""
    try:
        from nablaengine import engines
    except ImportError:
        if engine != "tree":
            raise ValueError(f"this NablaEngine has only the tree engine (asked for {engine!r})") from None
        return
    if engine == "tree":
        engines.prefer_tree(model)
    elif engines.choice() == "tree":  # forest is the default route; $DK_ENGINE=tree would override it
        raise ValueError("task.engine = forest but $DK_ENGINE=tree")
    # (engines.prefer_forest is not used: it would also drop the G1's COM-offset body, which the DR terms use)


def make(model, sizes, dr_pairs, dr_body, normal=3, clamp_kv=0, engine="forest"):
    """{batch size: nablaengine.jax_ffi.EnginePhysics} with the body kinematics as step outputs, built for `model`
    (its library is built once per GPU architecture and cached by the engine). dr_pairs: contact pairs whose friction
    is randomised per world; dr_body: the body whose centre-of-mass offset is randomised. normal / clamp_kv: the
    engine's gradient options (self-contact normal rule, actuator-damping rule of clamped actuators)."""
    from nablaengine.jax_ffi import EnginePhysics
    select(model, engine)
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_SENSOR)  # sensors are never read
    return {b: EnginePhysics(model, b, np.asarray(dr_pairs), dr_body, kinematics=True, use_model=True,
                             clamp_kv=clamp_kv, normal=normal, clamp_soft=None) for b in sizes}


def info(phys):
    """The engine library's identity for logs and config records."""
    i = phys.info
    return {k: i.get(k) for k in ("version", "commit", "dirty", "key", "arch", "built", "consts_sha256", "engine")}


def remat_policy():
    """The engine's rematerialisation policy (saves only its step tapes)."""
    from nablaengine import jax_ffi
    return jax_ffi.remat_policy()


def diagnostics():
    from nablaengine import jax_ffi
    d = jax_ffi.read_diagnostics(reset=True)
    return {k: v for k, v in d.items() if k in ("bwd_rows", "nonfinite_rows", "nonfinite_cotangent_rows",
                                                "fwd_iteration_limit_worlds", "replay_mismatch_worlds")}
