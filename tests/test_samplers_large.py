"""Large-library reset sampling (CPU): the bins draw, the hard floor, the failure-set probes, the exam scheduler and the
exam columns, and a few toy-task updates with all of them on."""

import json
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import toy_task
from nablapo.config import resolve
from nablapo.core import collector
from nablapo.core.trainer import Trainer
from nablapo.samplers import exams as ex_mod
from nablapo.samplers import reset as reset_mod
from nablapo.samplers.config import ExamConfig, SamplerConfig
from nablapo.samplers.probes import EvalGuidedResets
from nablapo.tasks import registry
from nablapo.tasks.api import SamplerSpace


def space(n_clips=7, seed=0, bin_size=10):
    rng = np.random.default_rng(seed)
    lengths = rng.integers(5, 60, n_clips)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    last = np.repeat(starts + lengths - 1, lengths)
    n = int(lengths.sum())
    return SamplerSpace("library", n, clip_starts=starts, clip_lengths=lengths, bin_size=bin_size,
                        valid=np.arange(n) < last)


def cfg(**kw):
    return SamplerConfig(**{"reset": "std", **kw})


def test_bin_masses_match_frame_probs():
    sp = space()
    st = {"stat": jnp.asarray(np.random.default_rng(1).uniform(0, 1, -(-sp.n // sp.bin_size))),
          "past": jnp.ones(-(-sp.n // sp.bin_size))}
    for uo in ("frames", "bins"):
        fr = reset_mod.make(sp, cfg(uniform_over=uo))
        bn = reset_mod.make(sp, cfg(uniform_over=uo, draw="bins"))
        st["past"] = fr.init()["past"]
        pf = np.asarray(fr.probs(st), np.float64)
        per_bin = np.bincount(np.arange(sp.n) // sp.bin_size, weights=pf)
        m = np.asarray(bn.bin_masses(st, bn.init_aux()))
        np.testing.assert_allclose(m, per_bin, atol=1e-6)


def test_bins_draw_distribution():
    sp = space(n_clips=40, seed=2, bin_size=7)
    s = reset_mod.make(sp, cfg(draw="bins", uniform_over="bins"))
    st = s.init()
    st["stat"] = jnp.asarray(np.random.default_rng(3).uniform(0, 0.2, s.n_bins))
    P = s.bin_probs(st, s.init_aux())
    m = np.asarray(s.bin_masses(st, s.init_aux()), np.float64)
    N = 400000
    f = np.asarray(jax.jit(reset_mod.sample_bin_frames, static_argnums=(3, 4))(
        jax.random.PRNGKey(0), P, jnp.asarray(sp.valid), sp.bin_size, N))
    assert np.all(sp.valid[f])
    cnt = np.bincount(f // sp.bin_size, minlength=s.n_bins)
    e = m * N
    chi2 = float(np.sum((cnt[e > 0] - e[e > 0]) ** 2 / e[e > 0]))
    dof = int((e > 0).sum()) - 1
    assert chi2 < dof + 6 * np.sqrt(2 * dof), (chi2, dof)
    assert cnt[e == 0].sum() == 0


def test_hard_floor():
    sp = space(n_clips=30, seed=4)
    s0, s1 = reset_mod.make(sp, cfg()), reset_mod.make(sp, cfg(hard_floor_q=0.2))
    stat = jnp.asarray(np.random.default_rng(5).uniform(-1, 1, s0.n_bins))
    w0, w1 = np.asarray(s0._weights(stat)), np.asarray(s1._weights(stat))
    assert w1.max() < w0.max()
    bc = np.asarray(s0.bin_count) > 0
    q = np.quantile(np.asarray(stat)[bc], 0.2)
    ref = np.asarray(s0._weights(jnp.maximum(stat, q)))
    np.testing.assert_allclose(w1, ref, rtol=1e-5, atol=1e-9)


def test_reprobe_failure_set():
    sp = space(n_clips=12, seed=6)
    c = cfg(probe_share=0.2, probe_tile=10, probe_lead=(2, 5), probe_reprobe=0.5)
    pr = EvalGuidedResets(sp, c, 8, 0)
    fall = {}

    def probe(f0):
        nal = np.full(len(f0), 4)
        fail = (f0 % 3) == 0
        fall.update({int(a): bool(b) for a, b in zip(f0, fail)})
        return nal, fail

    for _ in range(4):
        rec = pr.sweep(probe, "bins")
        assert rec["probe_set"] == len(pr.fails)
        fb, sh = pr.bin_focus
        if pr.fails:
            assert sh == 0.2 and abs(fb.sum() - 1) < 1e-5
    assert len(pr.fails) > 0


def test_exam_scheduler_and_hook():
    sp = space(n_clips=20, seed=7)
    sc = SamplerConfig(exams=ExamConfig(frac=(0.5, 1.0, 2, 4), every=3, queue=16, frontier_share=0.5))
    S = ex_mod.ExamScheduler(sp, sc, 8, 0)
    ex = S.init_device()
    nb = S.n_bins
    ex, front, rec = S.step(0, ex, lambda: jnp.ones(nb) / nb)
    assert S.k == 0 and rec is None
    ex, front, rec = S.step(2, ex, lambda: jnp.ones(nb) / nb)
    assert S.k == 4 and rec["exam_k"] == 4 and front is None and len(np.asarray(ex["queue"])) == 16
    d = np.asarray(ex["d"]).copy()
    d[:5] = [0.5, 0.95, 1.0, -1, 0.2]
    ff = np.asarray(ex["ff"]).copy()
    ff[:5] = [-1, -1, int(sp.clip_starts[2]) + 3, -2, -1]
    ex = {**ex, "d": jnp.asarray(d), "ff": jnp.asarray(ff)}
    S.enable_pre_exam(0.2)
    S.set_pre_exam(4, np.array([3]), np.array([1.2]), np.array([int(sp.clip_starts[3]) + 2]))
    ex, front, rec = S.step(5, ex, lambda: jnp.ones(nb) / nb)
    assert rec["front_clips"] == 2 and abs(front.sum() - 1) < 1e-5  # clip 2 (exam) and clip 3 (pre-exam, no exam)
    Df, sd, seen = S.fused(5, ex)
    assert seen[3] and Df[3] == pytest.approx(1.2)
    assert ex_mod.exam_frac_at(3, (0.5, 1.0, 2, 4)) == pytest.approx(0.625)


def test_exam_columns_step():
    sp = space(n_clips=5, seed=8)
    nc = 6
    cols = collector.ExamColumns(sp.clip_starts, nc, 100, 10, (1.0,), lambda k, p, t, n: jnp.zeros(n, jnp.int32))
    ex = {**ex_mod.init_device(nc, 5, 8), "k": jnp.int32(3), "queue": jnp.arange(8, dtype=jnp.int32) % 5}
    S2 = SimpleNamespace(index=jnp.arange(nc, dtype=jnp.int32))
    f = {"hazard_features": lambda s: jnp.stack([jnp.full(nc, 0.4), jnp.zeros(nc)], -1),
         "truncated": lambda s: jnp.zeros(nc, bool)}
    term = jnp.zeros(nc, bool)
    ex, done, new = cols.step(f, ex, S2, term, jnp.zeros(nc, bool))
    assert np.asarray(new).tolist() == [True] * 3 + [False] * 3  # columns entering exam mode
    assert np.asarray(ex["clip"])[:3].tolist() == [0, 1, 2] and int(ex["qptr"]) == 3
    ex, done, new = cols.step(f, ex, S2, jnp.array([True] + [False] * 5), jnp.zeros(nc, bool))
    assert float(ex["d"][0]) == pytest.approx(1.0) and int(ex["ff"][0]) == 0 and float(ex["fails"]) == 1
    assert float(ex["run"][1]) == pytest.approx(0.6)


def test_toy_run_with_large_library_sampler(tmp_path, monkeypatch):
    toy_task.register()
    monkeypatch.setattr(toy_task.ToyTask, "eval_env", lambda self, env: env, raising=False)
    data = {"task": {"family": "toy"},
            "learner": {"num_envs": 16, "actor": {"hidden": [16, 16], "latent": 4}, "critic": {"hidden": [16]},
                        "window": {"horizon": 4, "max_episode_steps": 30},
                        "collector": {"replay_steps": 4, "envs": 8, "utd": 0.5, "warmup": 3}},
            "sampler": {"reset": "std", "draw": "bins", "hard_floor_q": 0.1, "probe_share": 0.2, "probe_every": 2,
                        "probe_start": 1, "probe_tile": 10, "probe_lead": [2, 5], "probe_reprobe": 0.5,
                        "start_exam_share": 0.9,
                        "exams": {"frac": [0.5, 1.0, 1, 3], "every": 2, "queue": 16, "frontier_share": 0.5}},
            "run": {"updates": 8, "hours": 0.0, "log_every": 1, "ckpt_every": 8}}
    res = resolve(data=data)
    out = tmp_path / "run"
    Trainer(res.config, registry.get("toy")(res.config.task), out, log=lambda s: None).run()
    assert (out / "DONE").exists()
    recs = [json.loads(x) for x in (out / "log.jsonl").read_text().splitlines()]
    assert all(np.isfinite(r["actor_loss"]) for r in recs)
    assert any("exams" in r for r in recs) and any("probes" in r for r in recs)
