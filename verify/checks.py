"""Checks of the GPU verification suite (verify/run.py). Each check_<name>() returns measured values or raises;
Skip (injected by run.py) marks a check that cannot run on this machine."""


def check_gpu_available():
    """A CUDA device is visible to JAX."""
    try:
        import jax
    except ImportError as e:
        raise Skip(f"no jax: {e}")  # noqa: F821 - injected by run.py
    devs = [d for d in jax.devices() if d.platform == "gpu"]
    if not devs:
        raise Skip("no GPU visible to JAX")  # noqa: F821
    return {"devices": [d.device_kind for d in devs]}


def check_policy_loader():
    """The exported release of a run's newest light checkpoint (NumPy loader) equals the JAX actor at the training
    precision setting on observations of reset states of the run's task. Run: $NABLAPO_VERIFY_RUN."""
    import os
    import tempfile

    import jax
    import jax.numpy as jnp
    import numpy as np

    run = os.environ.get("NABLAPO_VERIFY_RUN")
    if not run:
        raise Skip("set NABLAPO_VERIFY_RUN to a run directory")  # noqa: F821
    from nablapo.cli.export import export
    from nablapo.config import resolve
    from nablapo.core import checkpoint
    from nablapo.core.trainer import actor_spec_for
    from nablapo.core.windows import batched
    from nablapo.eval.runner import light_checkpoints
    from nablapo.nets import actor as actor_net
    from nablapo.policy import load
    from nablapo.tasks import registry
    cfg = resolve(os.path.join(run, "config.resolved.toml")).config
    task = registry.get(cfg.task.family)(cfg.task)
    env = task.make_env()  # training env: observation noise as in training
    spec = actor_spec_for(env, cfg)
    u, path = light_checkpoints(run)[-1]
    arrays, _ = checkpoint.read(path)
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    n = 256
    f = batched(env, env.tables())
    valid = getattr(env, "valid", None)  # library reset spaces (tracking); one start frame otherwise
    starts = np.nonzero(valid)[0] if valid is not None else np.zeros(1, np.int64)
    idx = jnp.asarray(np.random.default_rng(0).choice(starts, n), jnp.int32)
    s = f["reset"](jax.random.split(jax.random.PRNGKey(0), n), idx)
    h, g = f["policy_obs"](s, jax.random.split(jax.random.PRNGKey(1), n))
    h, g = np.asarray(h), np.asarray(g)
    apply = actor_net.make(spec)[0]
    with tempfile.TemporaryDirectory() as d:
        export(run, d, u)
        pol = load(d)
        out = {}
        import dataclasses
        for prec in sorted({"fp32", spec.precision}):
            ap = actor_net.make(dataclasses.replace(spec, precision=prec))[0] if prec != spec.precision else apply
            with jax.default_matmul_precision("highest"):
                ref = np.asarray(ap(actor, jnp.asarray(h), jnp.asarray(g)))
            out[prec if prec == "fp32" else f"training_precision_{prec}"] = float(np.max(np.abs(pol.act(h, g) - ref)))
    out.update(update=u, backend=jax.default_backend(), action_rms=float(np.sqrt(np.mean(ref ** 2))))
    assert out["fp32"] < 1e-4, out
    return out


def check_terrain():
    """The terrain family on its NablaEngine terrain build: engine height rays against the source's surface (collision
    scene, and a sensor scene with a visual-only box), finite steps and window gradients from reset states."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from nablapo.data import menagerie_dir
    if not (menagerie_dir() / "unitree_g1" / "scene_mjx.xml").exists():
        raise Skip("no Menagerie G1 ($MENAGERIE_DIR)")  # noqa: F821
    try:
        import nablaengine  # noqa: F401
    except ImportError as e:
        raise Skip(f"no NablaEngine: {e}")  # noqa: F821
    from nablapo.tasks.terrain.config import TerrainConfig
    from nablapo.tasks.terrain.sensors import engine_heights
    from nablapo.tasks.terrain.source import Geometry, box_row
    from nablapo.tasks.terrain.task import TerrainTask
    n = 256
    task = TerrainTask(TerrainConfig(levels=4, pool_size=512))
    env = task.build({"batch_sizes": (n,)}).env
    e = env.bind(env.tables())
    rng = np.random.default_rng(0)
    xy = np.stack([rng.uniform(0, 32, 8000), rng.uniform(-6, 10, 8000)], -1).astype(np.float32)
    ze, _ = jax.jit(e.heights)(jnp.asarray(xy))
    zs, _ = jax.jit(env.source.heights)(jnp.asarray(xy))
    err = float(jnp.max(jnp.abs(ze - zs)))
    assert err < 0.02, f"engine heights vs the source's surface: {err}"
    g = env.source.geometry()
    vis = Geometry(boxes=g.boxes, hf_head=g.hf_head, hf_int=g.hf_int, hf_data=g.hf_data,
                   visual_boxes=np.asarray([box_row(1.0, 2.0, -0.5, 0.5, 0.0, 0.3)]))
    from nablaengine.sensors import jax_rays
    jax_rays.setup(terrain=vis.engine_terrain(sensor=True), backend="software")
    pts = np.asarray([[1.5, 0.0], [3.0, 0.0]], np.float32)
    zv, _ = jax.jit(lambda p: engine_heights(p, sensor_rays=True))(jnp.asarray(pts))
    np.testing.assert_allclose(np.asarray(zv), vis.height_np(pts[:, 0], pts[:, 1]), atol=1e-3)
    s = jax.jit(lambda k: e.batch_reset(k, n))(jax.random.PRNGKey(0))

    def obj(acts):
        st, tot = s, 0.0
        for t in range(4):
            s2 = e.batch_step(st, acts[t])
            tot = tot + e.reward(st, s2, acts[t])[0].sum()
            st = s2
        return tot, st
    (tot, s4), gr = jax.jit(jax.value_and_grad(obj, has_aux=True))(jnp.zeros((4, n, env.action_dim)))
    assert bool(jnp.all(jnp.isfinite(s4.qpos))) and bool(jnp.all(jnp.isfinite(gr))), "non-finite step or gradient"
    return {"height_err_max": round(err, 5), "visual_box_heights": [round(float(v), 4) for v in zv],
            "grad_norm": float(jnp.linalg.norm(gr)), "fell_after_4": float(jnp.mean(e.fell(s4)))}


BASELINE_SMOKE = ("baselines/configs/shac.toml", "baselines/configs/shac_mjw.toml",
                  "baselines/configs/ppo_beyondmimic.toml", "baselines/configs/ppo_supermimic_style.toml")


def smoke_configs():
    """The configs of check_train_smoke: every bench and demo config present in configs/ (a tree without some of them,
    such as an exported tree, runs the ones it has), then the baselines."""
    from pathlib import Path
    configs = Path(__file__).resolve().parents[1] / "configs"
    own = [p.relative_to(configs).as_posix() for d in ("bench", "demos") for p in sorted((configs / d).glob("*.toml"))]
    return own + list(BASELINE_SMOKE)


def check_train_smoke():
    """A few updates of every demo and bench config (each WM variant included) through nablapo-train, and of the SHAC and
    PPO baselines (baselines/shac.py, baselines/ppo.py): the run compiles, writes its resolved config, log and a light
    checkpoint, and every logged loss is finite. Evaluation inside training is off. Configs: $NABLAPO_VERIFY_CONFIGS (space-separated, relative to configs/, or baselines/configs/...),
    default all; a config whose data is missing ($LAFAN1_G1_DIR, $OMNIRETARGET_DIR, $DEXHAND_DIR) is skipped."""
    import json
    import math
    import os
    import subprocess
    import sys
    import tempfile
    import time
    from pathlib import Path

    import jax
    if not any(d.platform == "gpu" for d in jax.devices()):
        raise Skip("no GPU visible to JAX")  # noqa: F821
    root = Path(__file__).resolve().parents[1]
    names = os.environ.get("NABLAPO_VERIFY_CONFIGS", "").split() or smoke_configs()
    updates = int(os.environ.get("NABLAPO_VERIFY_UPDATES", "3"))
    need = {"tracking": "LAFAN1_G1_DIR", "joint": "LAFAN1_G1_DIR", "hoi": "OMNIRETARGET_DIR", "dexhand": "DEXHAND_DIR",
            "shac": "LAFAN1_G1_DIR", "ppo": "LAFAN1_G1_DIR"}
    out, failed = {}, []
    for name in names:
        var = next((v for k, v in need.items() if k in name), None)
        if var and not os.environ.get(var):
            out[name] = f"skipped: ${var} not set"
            continue
        with tempfile.TemporaryDirectory() as d:
            t0 = time.time()
            path = root / name if name.startswith("baselines/") else root / "configs" / name
            ppo = Path(name).name.startswith("ppo_")
            if ppo:  # iterations of 24 steps; light checkpoints at the start and the end
                cmd = [sys.executable, str(root / "baselines" / "ppo.py"), "train", str(path), "--out", d, "--set",
                       f"ppo.iters={updates}"]
            else:
                cmd = [sys.executable, "-m", "nablapo.cli.train", str(path), "--out", d, "--set",
                       f"run.updates={updates}", "run.log_every=1", f"run.ckpt_every={updates}", 'eval.protocol=""',
                       "eval.every=0", "eval.extra_protocols=[]"]
            r = subprocess.run(cmd, capture_output=True, text=True)
            logp = Path(d) / "log.jsonl"
            recs = [json.loads(x) for x in logp.read_text().splitlines()] if logp.exists() else []
            losses = [r_[k] for r_ in recs for k in ("actor_loss", "critic_loss", "loss", "value_loss") if k in r_]
            ok = (r.returncode == 0 and len(recs) >= (1 if ppo else updates) and losses
                  and all(math.isfinite(v) for v in losses)
                  and (Path(d) / "config.resolved.toml").exists() and any((Path(d) / "ckpt").glob("actor_*.npz")))
            out[name] = {"ok": bool(ok), "records": len(recs), "wall_s": round(time.time() - t0, 1),
                         "update_s": (recs[-1].get("iter_s") if ppo else recs[-1].get("update_s")) if recs else None,
                         "actor_loss": (recs[-1].get("loss") if ppo else recs[-1].get("actor_loss")) if recs else None}
            if not ok:
                out[name]["stderr_tail"] = r.stderr[-2000:]
                failed.append(name)
    assert not failed, {k: out[k] for k in failed}
    return out
