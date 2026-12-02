"""PPO baseline (Schulman et al. 2017, arXiv:1707.06347) on a task of the library.

The environment is a library task built from the [task] section of a library config (`task_config`, with
`task_set` overrides): its batched reset, policy and critic observations, step, reward, terminations and truncations,
and its reset space. PPO needs no gradients through the simulator.

An independent JAX implementation that follows rsl_rl's PPO (https://github.com/leggedrobotics/rsl_rl, BSD-3-Clause,
see THIRD_PARTY_NOTICES.md) with the BeyondMimic / mjlab motion-tracking settings: N envs x `steps` per iteration,
`epochs` x `minibatches`, one Adam over actor and critic with the adaptive-KL learning rate (per minibatch: lr / 1.5
above twice the target, x 1.5 below half of it, within [1e-5, 1e-2]), clip, clipped value loss, entropy bonus,
GAE(gamma, lambda), global grad-norm clip, a Gaussian policy with a per-joint state-independent log std, ELU MLPs,
running observation normalisers (sqrt(var + 1e-5), clipped to +-10, updated once per iteration after the update),
advantages normalised over the batch. Where it differs from rsl_rl: orthogonal initialisation (actor output scale
0.01), a per-joint log-std parameter, the normalisers use sqrt(var + 1e-5), clip at +-10 and are updated once per
iteration after the update; time-outs and clip ends bootstrap the value of the pre-reset next state through the reward
(r += gamma V(s')), terminations do not; the KL has no epsilon; the advantage std is the population std.

Reset sampling over the task's reset bins: `uniform` (over bins), `std` (the library's return-weighted sampler, with
the GAE return of visited states) or `beyondmimic` (Liao et al. 2025, arXiv:2508.08241: per bin an EMA, rate 0.001 per
step, of the terminations that ended there, sampling probability proportional to it plus 0.1 / bins, uniform within a
bin).

The mean action is the library's mlp actor (`nablapo.nets.actor`, input normalised by the observation normaliser), so
light checkpoints (`ckpt/actor_<iteration>.npz`) load with `nablapo.core.checkpoint` and export to the policy format.

  python baselines/ppo.py train baselines/configs/ppo_beyondmimic.toml --out runs/ppo_s0 [--set ppo.seed=1 ...]
  python baselines/ppo.py train --out runs/ppo_s0 --resume latest
  python baselines/ppo.py eval runs/ppo_s0 [--protocol lafan1_nominal_v1] [--iters I ...]
"""

import argparse
import json
import sys
import time
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class PPOConfig:
    seed: int = 0
    arch: str = "mlp"                      # mlp (input normalised) or enc_dec (the whole goal into the encoder, TF32)
    hidden: tuple = (512, 256, 128)        # actor widths (enc_dec: of the encoder and of the decoder)
    critic_hidden: tuple = ()              # critic MLP widths (empty: hidden)
    num_envs: int = 4096
    steps: int = 24                        # rollout steps per env per iteration
    epochs: int = 5
    minibatches: int = 4
    lr: float = 1e-3
    desired_kl: float = 0.01
    clip: float = 0.2
    value_coef: float = 1.0
    entropy: float = 0.005
    gamma: float = 0.99
    lam: float = 0.95
    max_grad_norm: float = 1.0
    init_std: float = 1.0
    max_episode_steps: int = 500
    reset_sampling: str = "beyondmimic"    # uniform | std | beyondmimic
    hours: float = 6.0                     # wall-clock budget (training time)
    iters: int = 10 ** 9
    ckpt_minutes: float = 15.0             # light checkpoints by wall clock
    ckpt_dense: tuple = (1.0, 2.0)         # (hours, minutes): every `minutes` during the first `hours`


def load(path, overrides=()):
    """(PPOConfig, task config path, task overrides) of a baseline config file with `--set ppo.key=value`."""
    data = tomllib.loads(Path(path).read_text())
    unknown = set(data) - {"task_config", "task_set", "ppo"}
    assert not unknown, f"{path}: unknown keys {sorted(unknown)}"
    vals = dict(data.get("ppo", {}))
    task_set = list(data.get("task_set", []))
    for o in overrides:
        k, v = o.split("=", 1)
        try:
            v = tomllib.loads(f"v = {v}")["v"]
        except tomllib.TOMLDecodeError:
            pass
        if k.startswith("ppo."):
            vals[k[4:]] = v
        else:
            task_set.append(o)
    names = {f.name for f in fields(PPOConfig)}
    assert set(vals) <= names, f"unknown ppo keys {sorted(set(vals) - names)}"
    vals = {k: tuple(v) if isinstance(v, list) else v for k, v in vals.items()}
    cfg = PPOConfig(**vals)
    assert cfg.reset_sampling in ("uniform", "std", "beyondmimic"), cfg.reset_sampling
    assert cfg.arch in ("mlp", "enc_dec"), cfg.arch
    assert cfg.desired_kl > 0
    return cfg, (Path(path).parent / data["task_config"]).resolve(), task_set


def gauss_logp(a, mu, log_std):
    return jnp.sum(-0.5 * ((a - mu) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * jnp.log(2 * jnp.pi), -1)


def norm_update(norm, x):
    """Running mean / variance (Chan et al.) over the rows of x; norm = (mean, var, count)."""
    mean, var, count = norm
    bm, bv, bc = x.mean(0), x.var(0), jnp.float32(x.shape[0])
    delta, tot = bm - mean, count + bc
    return (mean + delta * bc / tot, (var * count + bv * bc + delta ** 2 * count * bc / tot) / tot, tot)


def normalize(norm, x):
    return jnp.clip((x - norm[0]) / jnp.sqrt(norm[1] + 1e-5), -10.0, 10.0)


def actor_spec(env, cfg):
    from nablapo.nets.actor import ActorSpec
    if cfg.arch == "enc_dec":
        return ActorSpec("enc_dec", env.obs.hist_dim, env.obs.goal_dim, env.action_dim, tuple(cfg.hidden), latent=32,
                         decoder_tail=0, out_scale=0.01, activation="elu", precision="tf32", init="orthogonal")
    return ActorSpec("mlp", env.obs.hist_dim, env.obs.goal_dim, env.action_dim, tuple(cfg.hidden), out_scale=0.01,
                     activation="elu", precision="fp32", init="orthogonal", input_norm=True, input_norm_eps=1e-5)


def build_task(task_config, task_set):
    from nablapo.config import resolve
    from nablapo.tasks import registry
    res = resolve(task_config, task_set)
    return res, registry.get(res.config.task.family)(res.config.task)


def train(cfg, task_config, task_set, out, resume=None, log=print):
    from nablapo.config import write_record
    from nablapo.core import checkpoint
    from nablapo.core.tree import select
    from nablapo.core.windows import batched
    from nablapo.nets import actor as actor_net
    from nablapo.nets.mlp import mlp_apply, mlp_init
    from nablapo.samplers import SamplerConfig
    from nablapo.samplers import reset as reset_mod

    out = Path(out)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    res, task = build_task(task_config, task_set)
    write_record(res, out)
    (out / "ppo.json").write_text(json.dumps({"ppo": cfg.__dict__, "task_config": str(task_config),
                                              "task_set": task_set}, indent=1, default=list) + "\n")
    n, T = cfg.num_envs, cfg.steps
    built = task.build({"batch_sizes": (n,)})
    env, space = built.env, built.space
    assert space.kind == "library", "PPO baseline: tasks with a library reset space"
    tables = env.tables()
    spec = actor_spec(env, cfg)
    act_apply = actor_net.make(spec)[0]
    obs_dim, cdim = env.obs.hist_dim + env.obs.goal_dim, env.obs.critic_dim
    log(f"ppo: task {res.config.task.family}, {built.record.get('clips')} clips, envs {n}, steps {T}, obs {obs_dim}, "
        f"critic {cdim}, physics {built.record['physics'].get('backend')}")

    key = jax.random.PRNGKey(cfg.seed)
    key, ka, kc = jax.random.split(key, 3)
    actor = actor_net.init(ka, spec)
    actor["log_std"] = jnp.full(env.action_dim, np.log(cfg.init_std), jnp.float32)
    params = {"actor": actor, "critic": mlp_init(kc, [cdim, *(cfg.critic_hidden or cfg.hidden), 1])}
    opt = optax.chain(optax.clip_by_global_norm(cfg.max_grad_norm),
                      optax.inject_hyperparams(optax.adam)(learning_rate=cfg.lr))
    opt_state = opt.init(params)
    zero_norm = lambda d: (jnp.zeros(d), jnp.ones(d), jnp.float32(1e-4))  # noqa: E731
    onorm, cnorm = zero_norm(obs_dim), zero_norm(cdim)

    def policy_mean(actor, hist, goal):
        return act_apply(actor, hist, goal)

    def value(critic, cnorm, cob):
        return mlp_apply(critic, normalize(cnorm, cob))[..., 0]

    sampler = reset_mod.make(space, SamplerConfig(reset="std" if cfg.reset_sampling == "std" else "uniform",
                                                  uniform_over="bins"))
    bins = sampler.bins
    n_bins = sampler.n_bins
    has = sampler.bin_count > 0
    valid = sampler.valid
    g_max = env.max_reward * (1 - cfg.gamma ** cfg.max_episode_steps) / (1 - cfg.gamma)
    samp = {**sampler.init(), "fail": jnp.zeros(n_bins)}

    @jax.jit
    def frame_probs(samp):
        if cfg.reset_sampling == "beyondmimic":  # failure EMA + 0.1 / bins, uniform within a bin
            w = jnp.where(has, samp["fail"] + 0.1 / has.sum(), 0.0)
            w = w / w.sum()
            return jnp.where(valid > 0, w[bins] / jnp.maximum(sampler.bin_count[bins], 1), 0.0)
        return sampler.probs(samp)

    def sample_resets(key, probs, tables):
        k1, k2 = jax.random.split(key)
        idx = jax.random.choice(k1, space.n, (n,), p=probs)
        return batched(env, tables)["reset"](jax.random.split(k2, n), idx)

    @jax.jit
    def rollout(params, cnorm, state, probs, key, tables):
        f = batched(env, tables)
        actor, critic = params["actor"], params["critic"]
        kr, ks = jax.random.split(key)
        reset_state = sample_resets(kr, probs, tables)  # one batch of reset states per iteration

        def body(s, k):
            k1, k2 = jax.random.split(k)
            hist, goal = f["policy_obs"](s, jax.random.split(k1, n))
            mu = policy_mean(actor, hist, goal)
            a = mu + jnp.exp(actor["log_std"]) * jax.random.normal(k2, mu.shape)
            cob = f["critic_obs"](s)
            s2 = f["step"](s, a)
            r, terms = f["reward"](s, s2, a)
            term = f["terminated"](s2)
            trunc = (f["truncated"](s2) | (s2.ep >= cfg.max_episode_steps)) & ~term
            v_next = value(critic, cnorm, f["critic_obs"](s2))
            r = jnp.where(jnp.isfinite(r), r, 0.0)
            v_next = jnp.where(jnp.isfinite(v_next), v_next, 0.0)
            done = term | trunc
            o = dict(hist=hist, goal=goal, cob=cob, a=a, mu=mu, logp=gauss_logp(a, mu, actor["log_std"]),
                     v=value(critic, cnorm, cob), r=r + cfg.gamma * v_next * trunc, raw_r=r, done=done,
                     term=term, index=s2.index, terms=terms)
            return select(done, reset_state, s2), o

        state, o = jax.lax.scan(body, state, jax.random.split(ks, T))
        v_last = value(critic, cnorm, f["critic_obs"](state))

        def back(c, x):
            adv_next, v_next = c
            r, v, d = x
            delta = r + cfg.gamma * v_next * (1.0 - d) - v
            adv = delta + cfg.gamma * cfg.lam * (1.0 - d) * adv_next
            return (adv, v), adv

        _, adv = jax.lax.scan(back, (jnp.zeros(n), v_last), (o["r"], o["v"], o["done"].astype(jnp.float32)),
                              reverse=True)
        o["adv"], o["ret"] = adv, adv + o["v"]
        return state, o

    @jax.jit
    def update(params, opt_state, onorm, cnorm, o, key):
        m = n * T
        flat = {k: o[k].reshape((m,) + o[k].shape[2:]) for k in ("hist", "goal", "cob", "a", "mu", "logp", "v",
                                                                  "adv", "ret")}
        flat["adv"] = (flat["adv"] - flat["adv"].mean()) / (flat["adv"].std() + 1e-8)
        old_log_std = params["actor"]["log_std"]
        mb = m // cfg.minibatches

        def loss_fn(p, b):
            mu = policy_mean(p["actor"], b["hist"], b["goal"])
            log_std = p["actor"]["log_std"]
            ratio = jnp.exp(gauss_logp(b["a"], mu, log_std) - b["logp"])
            surr = -jnp.mean(jnp.minimum(ratio * b["adv"], jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * b["adv"]))
            v = value(p["critic"], cnorm, b["cob"])
            v_clip = b["v"] + jnp.clip(v - b["v"], -cfg.clip, cfg.clip)
            vloss = jnp.mean(jnp.maximum((v - b["ret"]) ** 2, (v_clip - b["ret"]) ** 2))
            ent = jnp.sum(log_std + 0.5 * jnp.log(2 * jnp.pi * jnp.e))
            std, std_old = jnp.exp(log_std), jnp.exp(old_log_std)
            kl = jnp.mean(jnp.sum(log_std - old_log_std + (std_old ** 2 + (b["mu"] - mu) ** 2) / (2 * std ** 2) - 0.5,
                                  -1))
            return surr + cfg.value_coef * vloss - cfg.entropy * ent, (surr, vloss, kl)

        def mini(c, idx):
            p, s = c
            b = {k: v[idx] for k, v in flat.items()}
            (loss, (surr, vloss, kl)), g = jax.value_and_grad(loss_fn, has_aux=True)(p, b)
            lr = s[1].hyperparams["learning_rate"]  # adaptive schedule from the KL to the rollout policy
            lr = jnp.where(kl > 2 * cfg.desired_kl, jnp.maximum(1e-5, lr / 1.5),
                           jnp.where(kl < cfg.desired_kl / 2, jnp.minimum(1e-2, lr * 1.5), lr))
            s[1].hyperparams["learning_rate"] = lr
            u, s = opt.update(g, s, p)
            return (optax.apply_updates(p, u), s), jnp.stack([loss, surr, vloss, kl])

        perms = jnp.concatenate([jax.random.permutation(k, m)[None] for k in jax.random.split(key, cfg.epochs)])
        idx = perms.reshape(cfg.epochs * cfg.minibatches, mb)
        (params, opt_state), stats = jax.lax.scan(mini, (params, opt_state), idx)
        onorm = norm_update(onorm, jnp.concatenate([flat["hist"], flat["goal"]], -1))
        cnorm = norm_update(cnorm, flat["cob"])
        if "obs_norm" in params["actor"]:  # the mlp actor reads the observation normaliser
            params = {**params, "actor": {**params["actor"], "obs_norm": (onorm[0], onorm[1])}}
        return params, opt_state, onorm, cnorm, stats.mean(0)

    @jax.jit
    def sampler_update(samp, o):
        st = sampler.update({"stat": samp["stat"], "past": samp["past"]}, o["index"], o["ret"] / g_max)
        fails = jnp.zeros(n_bins).at[bins[o["index"].reshape(-1)]].add(o["term"].reshape(-1).astype(jnp.float32))
        return {**st, "fail": 0.999 ** T * samp["fail"] + 0.001 * fails}

    start_it, env_steps, wall0 = 0, 0, 0.0
    if "obs_norm" in params["actor"]:
        params["actor"]["obs_norm"] = (onorm[0], onorm[1])
    if resume:
        arrays, meta = checkpoint.read(resume)
        params = checkpoint.restore(arrays, "params", params)
        opt_state = checkpoint.restore(arrays, "opt_state", opt_state)
        onorm = checkpoint.restore(arrays, "onorm", onorm)
        cnorm = checkpoint.restore(arrays, "cnorm", cnorm)
        samp = checkpoint.restore(arrays, "sampler", samp)
        start_it, env_steps, wall0 = int(meta["update"]), int(meta["env_steps"]), float(meta["wall_s"])
        log(f"resumed from {resume} at iteration {start_it}")

    key, kr = jax.random.split(key)
    probs = frame_probs(samp)
    state = jax.jit(sample_resets)(kr, probs, tables)
    ages = jax.random.randint(jax.random.fold_in(kr, 1), (n,), 0, cfg.max_episode_steps)
    state = env.with_age(state, ages) if hasattr(env, "with_age") else state._replace(ep=ages.astype(state.ep.dtype))

    def save(it, wall_s):
        meta = {"update": it, "wall_s": wall_s, "env_steps": env_steps, "actor": "live", "algo": "ppo"}
        a = {k: v for k, v in params["actor"].items() if k != "log_std"}
        checkpoint.save(out / "ckpt" / f"actor_{it:06d}.npz", {"actor": a}, meta)
        checkpoint.save(out / "ckpt" / "full_latest.npz", {"params": params, "opt_state": opt_state, "onorm": onorm,
                                                           "cnorm": cnorm, "sampler": samp}, meta)

    logf = open(out / "log.jsonl", "a")
    t_start = time.time() - wall0
    next_ckpt = wall0
    t0 = time.time()
    it = start_it
    for it in range(start_it, cfg.iters):
        wall = time.time() - t_start
        if wall >= next_ckpt:
            save(it, wall)
            dense = next_ckpt < 3600 * cfg.ckpt_dense[0]
            next_ckpt += 60 * (cfg.ckpt_dense[1] if dense else cfg.ckpt_minutes)
        if wall >= 3600 * cfg.hours:
            break
        key, k1, k2 = jax.random.split(key, 3)
        t1 = time.time()
        state, o = rollout(params, cnorm, state, probs, k1, tables)
        params, opt_state, onorm, cnorm, st = update(params, opt_state, onorm, cnorm, o, k2)
        samp = sampler_update(samp, o)
        probs = frame_probs(samp)
        jax.block_until_ready(params)
        env_steps += n * T
        if it == start_it:
            log(f"first iteration (compile) {time.time() - t0:.0f}s")
        if it % 10 == 0 or it == cfg.iters - 1:
            mr = env.max_reward or 1.0
            rec = {"iter": it, "wall_s": time.time() - t_start, "iter_s": time.time() - t1, "env_steps": env_steps,
                   "loss": float(st[0]), "surr": float(st[1]), "value_loss": float(st[2]), "kl": float(st[3]),
                   "lr": float(opt_state[1].hyperparams["learning_rate"]),
                   "std": float(jnp.exp(params["actor"]["log_std"]).mean()),
                   "rew_mean": float(o["raw_r"].mean() / mr), "term_rate": float(o["term"].mean()),
                   **{f"rew/{k}": float(v.mean() / mr) for k, v in o["terms"].items()}}
            log(json.dumps(rec))
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            if not (np.isfinite(rec["loss"]) and np.isfinite(rec["value_loss"])):
                (out / "DIVERGED").write_text(str(it))
                return it
    save(it + 1, time.time() - t_start)  # actor_<N>: after N iterations
    (out / "DONE").write_text(str(it + 1))
    return it + 1


def evaluate(run, protocol=None, iters=None, out=None, log=print):
    """Evaluate light checkpoints of a PPO run with a protocol of configs/eval/ (default: the task config's
    [eval] protocol) through the task's evaluator; results in RUN/eval_<protocol>.json."""
    from nablapo.core import checkpoint
    from nablapo.core.trainer import jax_setup
    from nablapo.eval.runner import load_protocol, provenance
    from nablapo.nets import actor as actor_net
    jax_setup()
    run = Path(run)
    meta = json.loads((run / "ppo.json").read_text())
    cfg = PPOConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in meta["ppo"].items()})
    res, task = build_task(run / "config.resolved.toml", [])
    proto = load_protocol(protocol or res.config.eval.protocol)
    lib = task.library()
    env = task.make_env(lib, eval_mode=True)
    spec = actor_spec(env, cfg)
    ev = task.evaluator(proto, {"actor_spec": spec, "lib": lib})
    outp = Path(out) if out else run / f"eval_{proto['name']}.json"
    result = json.loads(outp.read_text()) if outp.exists() else {"run": run.name, "protocol": proto, "results": {}}
    cks = sorted((int(p.stem.split("_")[1]), p) for p in (run / "ckpt").glob("actor_*.npz"))
    for it, path in cks:
        if (iters and it not in iters) or str(it) in result["results"]:
            continue
        arrays, m = checkpoint.read(path)
        actor = checkpoint.restore(arrays, "actor", actor_net.init(jax.random.PRNGKey(0), spec))
        rec = ev.evaluate(actor)
        rec.update(update=it, wall_s=m["wall_s"], provenance=provenance(run, path, proto))
        result["results"][str(it)] = rec
        outp.write_text(json.dumps(result))
        log(json.dumps({"iter": it, **{k: rec[k] for k in ("full_norm_return", "failed_clips", "wall_s") if k in rec}}))
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description="PPO baseline on a library task")
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("config", nargs="?", help="baseline config (baselines/configs/ppo_*.toml); not with --resume")
    t.add_argument("--out", required=True)
    t.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE", help="ppo.<key>=v or task.<key>=v overrides")
    t.add_argument("--resume", default=None, help="'latest' (OUT/ckpt/full_latest.npz) or a path")
    e = sub.add_parser("eval")
    e.add_argument("run")
    e.add_argument("--protocol", default=None)
    e.add_argument("--iters", type=int, nargs="+", default=None)
    e.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from nablapo.core.trainer import jax_setup
    if a.cmd == "eval":
        evaluate(a.run, a.protocol, a.iters, a.out)
        return 0
    jax_setup()
    out = Path(a.out)
    resume = None
    if a.resume:
        resume = out / "ckpt" / "full_latest.npz" if a.resume == "latest" else Path(a.resume)
        meta = json.loads((out / "ppo.json").read_text())
        cfg = PPOConfig(**{k: tuple(v) if isinstance(v, list) else v for k, v in meta["ppo"].items()})
        task_config, task_set = out / "config.resolved.toml", []
    else:
        assert a.config, "give a config (or --resume)"
        cfg, task_config, task_set = load(a.config, a.set)
    train(cfg, task_config, task_set, out, resume, log=lambda s: print(s, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
