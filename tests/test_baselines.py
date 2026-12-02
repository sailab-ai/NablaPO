"""The PPO and SHAC baselines (baselines/): their configs load and resolve, and each builds and runs a few updates on
the toy task (CPU)."""

import importlib.util
import json
import tomllib
from pathlib import Path

import jax
import numpy as np
import pytest

import toy_task
from nablapo.config import resolve
from nablapo.core import checkpoint
from nablapo.core.trainer import Trainer
from nablapo.tasks import registry

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "baselines" / "configs"


def load_module(name):
    spec = importlib.util.spec_from_file_location(f"baseline_{name}", ROOT / "baselines" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module", autouse=True)
def toy():
    toy_task.register()


def test_shac_configs():
    want = {"shac": (0.0, 1e6, "engine"), "shac_mjw": (0.0, 1e6, "warp"), "shac_guard_changes": (0.1, 0.0, "engine"),
            "shac_guard_changes_mjw": (0.1, 0.0, "warp")}
    for name, (elem, halt, physics) in want.items():
        v = resolve(CONFIGS / f"{name}.toml").values
        assert (v["learner.optim.elem_clip"], v["learner.optim.halt_grad_norm"], v["task.physics"]) == \
            (elem, halt, physics), name
        assert not v["learner.targets.enabled"] and v["learner.window.horizon"] == 32
        assert v["learner.window.cot_clip"] == 0.0 and v["learner.collector.replay_steps"] == 0
        assert v["learner.actor.input_ema"] == 0.01 and v["sampler.reset"] == "uniform"
        assert resolve(CONFIGS / f"{name}.toml").techniques == []


def test_ppo_configs():
    ppo = load_module("ppo")
    for name in ("ppo_beyondmimic", "ppo_supermimic_style"):
        cfg, task_config, task_set = ppo.load(CONFIGS / f"{name}.toml")
        assert task_config.exists() and task_set == []
        assert resolve(task_config).config.task.family == "tracking"
    assert ppo.load(CONFIGS / "ppo_beyondmimic.toml")[0].reset_sampling == "beyondmimic"
    assert ppo.load(CONFIGS / "ppo_supermimic_style.toml")[0].arch == "enc_dec"


def shac_on_toy(tmp_path, *overrides):
    """shac.toml's learner, sampler and run settings on the toy task."""
    data = tomllib.loads((CONFIGS / "shac.toml").read_text())
    data["task"] = {"family": "toy"}
    data.pop("eval")
    res = resolve(data=data, overrides=["learner.num_envs=16", "learner.actor.hidden=[16, 16]", "learner.actor.latent=4",
                                        "learner.critic.hidden=[16]", "learner.window.horizon=4", "run.updates=3",
                                        "run.hours=0.0", "run.log_every=1", "run.ckpt_every=3",
                                        "learner.window.max_episode_steps=30", *overrides])
    out = tmp_path / "run"
    Trainer(res.config, registry.get("toy")(res.config.task), out, log=lambda s: None).run()
    return out


def test_shac_runs(tmp_path):
    out = shac_on_toy(tmp_path)
    assert (out / "DONE").exists()
    recs = [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()]
    assert len(recs) >= 3 and all(np.isfinite(r["actor_loss"]) and np.isfinite(r["critic_loss"]) for r in recs)
    arrays, _ = checkpoint.read(sorted((out / "ckpt").glob("actor_*.npz"))[-1])
    mean = arrays["actor/['obs_norm'][0]"]
    assert mean.shape == (4,) and np.all(np.isfinite(mean)) and np.any(mean != 0)  # set from the first batch


def test_shac_guard_halts(tmp_path):
    out = shac_on_toy(tmp_path, "learner.optim.halt_grad_norm=1e-12")
    rec = json.loads((out / "HALTED").read_text())
    assert rec["update"] == 0 and not (out / "DONE").exists()


@pytest.mark.parametrize("sampling,arch", [("beyondmimic", "mlp"), ("std", "enc_dec"), ("uniform", "mlp")])
def test_ppo_runs(tmp_path, sampling, arch):
    ppo = load_module("ppo")
    task_cfg = tmp_path / "toy.toml"
    task_cfg.write_text('[task]\nfamily = "toy"\n')
    cfg = ppo.PPOConfig(arch=arch, hidden=(16, 16), num_envs=16, steps=4, epochs=2, minibatches=2, iters=3, hours=1.0,
                        reset_sampling=sampling, max_episode_steps=30)
    out = tmp_path / "run"
    n = ppo.train(cfg, task_cfg, [], out, log=lambda s: None)
    assert n == 3 and (out / "DONE").exists()
    recs = [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()]
    assert recs and all(np.isfinite(r["loss"]) for r in recs)
    from nablapo.nets import actor as actor_net
    env = toy_task.ToyEnv(5.0)
    spec = ppo.actor_spec(env, cfg)
    arrays, meta = checkpoint.read(out / "ckpt" / "actor_000003.npz")
    actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
    assert meta["update"] == 3 and all(np.all(np.isfinite(x)) for x in jax.tree_util.tree_leaves(actor))
    n2 = ppo.train(cfg._replace(iters=5) if hasattr(cfg, "_replace") else type(cfg)(**{**cfg.__dict__, "iters": 5}),
                   task_cfg, [], out, resume=out / "ckpt" / "full_latest.npz", log=lambda s: None)
    assert n2 == 5
