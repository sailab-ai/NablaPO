"""Runs released bench policies (nablapo.policy/1 directories) through nablapo.policy.load in their original
simulators and compares the mean return with the one of the model manifest (nablapo/data/models.toml): dm_control
suite tasks (task seed seed*1000+i for episode i, the observation dict flattened in its key order) and Brax v2
environments (mjx backend, episode i starting from jax.random.split(PRNGKey(seed), episodes)[i], 1000 steps or until
termination). Needs numpy, nablapo, and dm_control / brax. While the manifest's model repository is not set (the
policies are not published yet), it prints that and exits with status 0 without running anything.

  python tools/check_bench_policies.py RELEASE_ROOT [--episodes 10] [--seed 12345]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def run_dmc(env_name, pol, episodes, seed):
    from dm_control import suite
    dom, task = env_name.split("-", 1)
    rets = []
    for i in range(episodes):
        env = suite.load(dom, task.replace("-", "_"), task_kwargs={"random": seed * 1000 + i})
        ts, ret = env.reset(), 0.0
        while not ts.last():
            o = np.concatenate([np.asarray(v, np.float64).reshape(-1) for v in ts.observation.values()])
            a = pol.targets(pol.act(o[None].astype(np.float32), np.zeros((1, 0), np.float32)))[0]
            ts = env.step(a)
            ret += ts.reward or 0.0
        rets.append(ret)
    return rets


def run_brax(env_name, pol, episodes, seed):
    import jax
    from brax import envs
    env = envs.get_environment(env_name, backend="mjx")
    step, reset = jax.jit(env.step), jax.jit(env.reset)
    rets = []
    for k in jax.random.split(jax.random.PRNGKey(seed), episodes):
        s, ret = reset(k), 0.0
        for _ in range(1000):
            a = pol.targets(pol.act(np.asarray(s.obs)[None].astype(np.float32), np.zeros((1, 0), np.float32)))[0]
            s = step(s, a)
            ret += float(s.reward)
            if float(s.done) > 0:
                break
        rets.append(ret)
    return rets


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from nablapo.data import NOT_PUBLISHED, models, policies_published
    if not policies_published():
        print(f"skipped: {NOT_PUBLISHED}")
        return 0
    from nablapo.policy import load
    recorded = {p["name"]: p["evaluation"]["mean_return"] for p in models()["policy"] if p["task"] == "bench"}
    res = {}
    for d in sorted(p for p in Path(a.root).iterdir() if (p / "policy_spec.json").exists()):
        if a.only and d.name not in a.only:
            continue
        pol = load(d)
        t = pol.spec["task"]
        rets = (run_brax if t["suite"].startswith("brax") else run_dmc)(t["env"], pol, a.episodes, a.seed)
        rec = recorded[d.name]
        res[d.name] = {"mean_return": round(float(np.mean(rets)), 2), "recorded": rec,
                       "diff": round(float(np.mean(rets)) - rec, 2)}
        print(d.name, json.dumps(res[d.name]), flush=True)
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
