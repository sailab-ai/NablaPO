"""Plays of the evaluated (EMA) policy through the world model, without noise and without resets: the pre-exams
([wm.pre_exam]) and the deployment stream ([sampler.stream]). Library reset spaces only (clips with first frames).

Pre-exams: every `every` updates, clips play `steps` steps from their first frame. Per clip: the max danger ratio
max_k (1 - margin_k / h_k) over the task's hazard features while alive (alive until the clip end or the first step with
danger >= 1) and the first failure frame (-1: none). The results go to the exam scheduler through its hook (see
PreExamTable for the interface); the scheduler fuses them with its exam margins.

Deployment stream: `envs` worlds play clips from their first frame (clip probability proportional to 1 / length),
`steps` steps per update, restarting at a new clip at a fall (TaskEnv.terminated) or a clip end (TaskEnv.truncated).
From update `start` (after `burn` advances) the last `share` of the window starts are stream worlds whose clip has a
whole window left (collector.draw_starts' merge). The stream rows live in the tables ("stream/rows", "stream/on").
"""

import time

import jax
import jax.numpy as jnp
import numpy as np

from .windows import batched


def make_play(env, wmodel, act_apply, steps):
    """play(actor, wp, s0, key, tables) -> (final state, danger (steps, B), reset-space index after each step
    (steps, B)): `steps` steps of the deterministic policy through the world model from s0."""
    th = jnp.asarray(env.hazard_thresholds, jnp.float32)

    def play(actor, wp, s0, key, tables):
        f = batched(env, tables)
        e = f["env"]
        nb = jax.tree_util.tree_leaves(s0)[0].shape[0]

        def body(s, k):
            hist, goal = f["policy_obs"](s, jax.random.split(k, nb))
            s2 = wmodel.apply(e, wp, s, act_apply(actor, hist, goal))
            hf = f["hazard_features"](s2)
            danger = jnp.max(1.0 - hf[:, 0::2] / th, -1)
            return s2, (danger, s2.index)

        sH, (d, idx) = jax.lax.scan(body, s0, jax.random.split(key, steps))
        return jax.lax.stop_gradient(sH), d, idx
    return play


def pre_exam_todo(Df, seen_pre, clip_ids, n_round, rot, near):
    """The clips a pre-exam plays: all of them until each has a pre-exam score, then those with a fused margin >= near
    plus the rotation slice clip_id % rot == n_round % rot."""
    clip_ids = np.asarray(clip_ids)
    if not np.all(seen_pre):
        return clip_ids
    return clip_ids[(np.asarray(Df) >= near) | ((clip_ids % rot) == (n_round % rot))]


def pre_exam_scan(danger, frames, last, start_frames):
    """Per clip, from a pre-exam's per-step danger ratio (steps, B) and reference frames after each step (steps, B), the
    clip's last frame (B,): the max danger over the alive steps, the first failure frame (-1: none) and the frame of the
    max (alive until the clip end or the first step with danger >= 1)."""
    danger, frames = np.asarray(danger), np.asarray(frames)
    B = danger.shape[1]
    alive = np.ones(B, bool)
    dmax = np.zeros(B)
    ff = np.full(B, -1, np.int64)
    pk = np.asarray(start_frames).copy()
    for d, f1 in zip(danger, frames):
        pk = np.where(alive & (d > dmax), f1, pk)
        dmax = np.where(alive, np.maximum(dmax, d), dmax)
        ff = np.where(alive & (d >= 1), f1, ff)
        alive &= (f1 < last) & (d < 1)
    return dmax, ff, pk


class PreExamTable:
    """The exam-scheduler hook of the pre-exams, standalone (no exam scheduler attached): it keeps the pre-exam
    results and is active from wm.pre_exam.start. An exam scheduler replaces it (Trainer.exam_hook) with the same
    methods:
      pre_exam_active(it) -> bool                     pre-exams may run at update it (exams have started)
      pre_exam_margin(it) -> (n_clips,) float          the fused margin of each clip (selects the clips replayed)
      set_pre_exam(clip_ids, danger, failed, update)   a round's results: max danger ratio, first failure frame (-1)
    """

    def __init__(self, n_clips, start):
        self.start = start
        self.PD = np.full(n_clips, np.nan)
        self.PT = np.full(n_clips, np.nan)
        self.PF = np.full(n_clips, -2, np.int64)

    def pre_exam_active(self, it):
        return it >= self.start

    def pre_exam_margin(self, it):
        return np.where(np.isfinite(self.PD), self.PD, 0.0)

    def set_pre_exam(self, clip_ids, danger, failed, update):
        self.PD[clip_ids], self.PF[clip_ids], self.PT[clip_ids] = danger, failed, float(update)


class PreExams:
    """The pre-exam rounds of a run (host side)."""

    def __init__(self, cfg, space, env, wmodel, act_apply, hook=None):
        assert space.kind == "library" and space.clip_starts is not None, "wm.pre_exam: a library reset space"
        self.cfg = cfg
        self.starts = np.asarray(space.clip_starts, np.int64)
        self.lasts = self.starts + np.asarray(space.clip_lengths, np.int64) - 1
        n = len(self.starts)
        self.hook = hook if hook is not None else PreExamTable(n, cfg.start)
        self.seen = np.zeros(n, bool)
        self.PD = np.full(n, np.nan)
        self.n, self.last = 0, None
        self.ch = min(50, cfg.steps)
        assert cfg.steps % self.ch == 0, "wm.pre_exam.steps: a multiple of 50 (or at most 50)"
        self.play = jax.jit(make_play(env, wmodel, act_apply, self.ch))
        self.init = jax.jit(lambda frames, key, tables: batched(env, tables)["reset"](
            jax.random.split(key, frames.shape[0]), frames))

    def due(self, it):
        return self.hook.pre_exam_active(it) and (self.last is None or it - self.last >= self.cfg.every)

    def run(self, it, actor, wp, key, tables):
        """One round at update it with the evaluated actor; returns its log record."""
        t0 = time.time()
        self.last = it
        cfg = self.cfg
        todo = pre_exam_todo(self.hook.pre_exam_margin(it), self.seen, np.arange(len(self.starts)), self.n, cfg.rot,
                             cfg.near)
        self.n += 1
        B = cfg.batch
        for b0 in range(0, len(todo), B):
            c = todo[b0:b0 + B]
            cp = np.concatenate([c, np.repeat(c[-1:], B - len(c))])
            f0 = self.starts[cp].astype(np.int32)
            st = self.init(jnp.asarray(f0), jax.random.fold_in(key, 8100 + it + b0), tables)
            dl, fl = [], []
            for ch in range(cfg.steps // self.ch):
                st, d_, fr_ = self.play(actor, wp, st, jax.random.fold_in(key, 8200 + ch), tables)
                dl.append(np.asarray(d_))
                fl.append(np.asarray(fr_))
            dmax, ff, _ = pre_exam_scan(np.concatenate(dl), np.concatenate(fl), self.lasts[cp], f0)
            k = len(c)
            self.hook.set_pre_exam(c, dmax[:k], ff[:k], it)
            self.PD[c], self.seen[c] = dmax[:k], True
        p = self.PD
        return {"update": it, "clips": int(len(todo)), "seconds": round(time.time() - t0, 1),
                "fail": int(np.sum(p >= 1)), "near": int(np.sum((p >= 0.8) & (p < 1)))}


class Stream:
    """The deployment stream of window starts (host side and its compiled advance / merge)."""

    def __init__(self, cfg, space, env, wmodel, act_apply, horizon, n):
        assert space.kind == "library" and space.clip_starts is not None, "sampler.stream: a library reset space"
        assert "ref_last" in env.tables(), "sampler.stream: a task with a ref_last table (each frame's clip end)"
        self.cfg, self.on = cfg, False
        V = cfg.envs
        starts = jnp.asarray(np.asarray(space.clip_starts), jnp.int32)
        cdf = jnp.asarray(np.cumsum(1.0 / np.maximum(np.asarray(space.clip_lengths, np.float64), 1.0)), jnp.float32)
        play = make_play(env, wmodel, act_apply, cfg.steps)

        def resets(key, tables):
            """V fresh worlds at the first frame of clips drawn with probability ~ 1 / length."""
            k1, k2 = jax.random.split(key)
            c = jnp.searchsorted(cdf, jax.random.uniform(k1, (V,)) * cdf[-1], side="right")
            frames = starts[jnp.minimum(c, starts.shape[0] - 1)]
            return batched(env, tables)["reset"](jax.random.split(k2, V), frames)

        def advance(actor, wp, rows, key, tables):
            e = env.bind(tables)
            st = e.restore(rows) if getattr(e, "batched", False) else jax.vmap(e.restore)(rows)
            k2, k3 = jax.random.split(key)
            s2, _, _ = play(actor, wp, st, k2, tables)
            f = batched(env, tables)
            fell = f["terminated"](s2)
            done = fell | f["truncated"](s2)
            new = resets(k3, tables)
            s3 = jax.tree_util.tree_map(lambda a, b: jnp.where(done.reshape((-1,) + (1,) * (a.ndim - 1)), b, a), s2, new)
            return env.compact(s3), jnp.sum(done), jnp.sum(fell)

        self.k = int(n * cfg.share)
        k_ds = self.k

        def merge(rows, key, tables):
            """The last k of the replay rows replaced by random stream worlds with a whole window left in their clip
            (once the stream is on)."""
            if k_ds == 0:
                return rows
            j = jax.random.randint(key, (k_ds,), 0, V)
            rs = jax.tree_util.tree_map(lambda x: x[j], tables["stream/rows"])
            idx = rs["index"]
            ok = tables["stream/on"] & (idx + horizon <= tables["ref_last"][idx])
            mix = lambda v, s: v.at[-k_ds:].set(jnp.where(ok.reshape((-1,) + (1,) * (v.ndim - 1)),  # noqa: E731
                                                          s.astype(v.dtype), v[-k_ds:]))
            return {kk: jax.tree_util.tree_map(mix, v, rs[kk]) if kk in rs else v for kk, v in rows.items()}

        self.merge = merge
        self.j_init = jax.jit(lambda key, tables: env.compact(resets(key, tables)))
        self.j_advance = jax.jit(advance)
        self.acc = (0.0, 0.0)

    def tables0(self, key, tables):
        """The stream's table entries before it starts."""
        return {"stream/rows": self.j_init(key, tables), "stream/on": jnp.bool_(False)}

    def step(self, it, actor, wp, key, tables, log):
        """Advance the stream at update it (from cfg.start; burn-in when it starts); returns the tables."""
        nadv = 1
        if not self.on:
            t0 = time.time()
            tables = {**tables, "stream/rows": self.j_init(jax.random.fold_in(key, 7001), tables)}
            nadv = self.cfg.burn + 1
        for j in range(nadv):
            rows, e, f = self.j_advance(actor, wp, tables["stream/rows"],
                                        jax.random.fold_in(jax.random.fold_in(key, 7002), it * 1000 + j), tables)
            tables = {**tables, "stream/rows": rows}
            self.acc = (self.acc[0] + e, self.acc[1] + f)
        if not self.on:
            self.on = True
            tables = {**tables, "stream/on": jnp.bool_(True)}
            log(f"update {it}: deployment stream on, {self.cfg.envs} worlds, share {self.cfg.share}, burn-in "
                f"{self.cfg.burn} x {self.cfg.steps} steps in {time.time() - t0:.1f} s")
        return tables

    def take_counts(self):
        """[episode ends, falls] of the stream since the last call."""
        out = [float(self.acc[0]), float(self.acc[1])]
        self.acc = (0.0, 0.0)
        return out
