"""Exams and frontier practice ([sampler.exams]), host side.

From update START the first k = round(f x collector envs) collector columns are exam columns: each plays a whole clip
from its first frame to the clip end with no time limit (core.collector: the device side, the per-clip exam table).
Every `every` updates the host reads the exam table and builds:
  - the exam clip queue (BlinkMimic 2's exam_sample): a share `mix[0]` of the clips by margin priority (clips whose
    last exam came close to failing, with a standard deviation that grows with the exam's age), `mix[1]` by training
    failure (the reset sampler's weight of the clip's hardest bin), the rest uniform;
  - the frontier masses: every clip whose last exam failed gets the same reset mass, spread uniformly over its frames
    from `frontier_win` before the failure to the clip end, summed per sampler bin (sampler.draw = bins).

Pre-exams (another subsystem: clips played from their first frame in a world model) enter through
ExamScheduler.set_pre_exam: their per-clip max danger ratio fuses with the exam margin for the priority
(fused_priority_weights), and a pre-exam failure feeds the frontier of clips that have no exam.

Pure numpy; the functions are a port of the reference trainer's exam scheduler."""

import jax
import jax.numpy as jnp
import numpy as np


def exam_frac_at(it, sched):
    """Exam share of the collector columns at update it; sched = (F0, F1, START, RAMP): 0 before START, then F0 rising
    linearly to F1 over RAMP updates (RAMP <= 0: F0 from START on)."""
    f0, f1, start, ramp = sched
    if it < start:
        return 0.0
    if ramp <= 0:
        return float(f0)
    return float(f0 + (f1 - f0) * min(1.0, (it - start) / ramp))


def priority_weights(D, T, now, s0, v):
    """Margin priority per clip: D the last exam's margin (< 0: never examined), T the update of that exam.
    sd = sqrt(s0^2 + v * age), z = (1 - D) / sd, weight exp(-z^2 / 2) / sd for examined clips with z <= 3."""
    seen = D >= 0
    sd = np.sqrt(s0 ** 2 + v * np.maximum(now - T, 0.0))
    z = (1.0 - D) / sd
    return np.where(seen & (z <= 3.0), np.exp(-0.5 * z ** 2) / sd, 0.0)


def _draw(rng, w, k):
    """Up to k distinct indices with probability proportional to w (without replacement); fewer when w has < k
    positives."""
    pos = np.flatnonzero(w > 0)
    k = min(k, len(pos))
    if k <= 0:
        return np.zeros(0, np.int64)
    p = w[pos] / w[pos].sum()
    return rng.choice(pos, size=k, replace=False, p=p)


def exam_queue(rng, wp, prior, n_clips, size, mix, in_flight=None):
    """size exam clips: each draw's source by mix = (P, Q) (priority, training failure, rest uniform); priority draws
    and training-failure draws without replacement and not of clips in flight, the unfilled ones spill to the next
    source, then uniform. Returns (clips int32 (size,), counts per source [priority, failure, uniform])."""
    p, q = mix
    src = rng.choice(3, size=size, p=np.asarray([p, q, max(0.0, 1.0 - p - q)])
                     / max(p + q + max(0.0, 1.0 - p - q), 1e-12))
    out = rng.integers(0, n_clips, size=size)
    wp = np.asarray(wp, np.float64).copy()
    prior = np.asarray(prior, np.float64).copy()
    if in_flight is not None and len(in_flight):
        wp[in_flight] = 0.0
        prior[in_flight] = 0.0
    m0 = np.flatnonzero(src == 0)
    c0 = _draw(rng, wp, len(m0))
    out[m0[:len(c0)]] = c0
    src[m0[len(c0):]] = 1
    prior[c0] = 0.0
    m1 = np.flatnonzero(src == 1)
    c1 = _draw(rng, prior, len(m1))
    out[m1[:len(c1)]] = c1
    src[m1[len(c1):]] = 2
    return out.astype(np.int32), np.bincount(src, minlength=3)


def clip_of_bins(starts, n_bins, bin_size):
    """The clip of each sampler bin's first frame."""
    return np.clip(np.searchsorted(np.asarray(starts), np.arange(n_bins) * bin_size, side="right") - 1, 0,
                   len(starts) - 1)


def clip_prior(bin_w, bin_clip, n_clips):
    """Training-failure weight per clip: its hardest bin's weight (max over the clip's bins)."""
    out = np.zeros(n_clips)
    np.maximum.at(out, bin_clip, np.asarray(bin_w, np.float64))
    return out


def frontier_masses(ff, starts, lasts, n_bins, bin_size, win):
    """Frontier reset masses per bin: every clip whose last exam failed (ff >= 0, a global frame) gets the same total
    mass, spread uniformly over its frames [max(start, ff - win), last); the frames' masses summed per bin. Returns
    (masses normalised (n_bins,) float32 or None when no clip failed, number of failing clips)."""
    ff = np.asarray(ff)
    fail = np.flatnonzero(ff >= 0)
    if len(fail) == 0:
        return None, 0
    m = np.zeros(n_bins, np.float64)
    for c in fail:
        lo = max(int(starts[c]), int(ff[c]) - win)
        hi = max(int(lasts[c]), lo + 1)  # frames lo..hi-1 (the last frame is not a valid start)
        b0, b1 = lo // bin_size, (hi - 1) // bin_size
        w = 1.0 / (hi - lo)
        for b in range(b0, b1 + 1):
            m[b] += w * (min(hi, (b + 1) * bin_size) - max(lo, b * bin_size))
    return (m / m.sum()).astype(np.float32), len(fail)


def fused_margin(D, T, PD, PT, now, s0, v, s_pre):
    """Two measurements of each clip's margin, the last exam's D (< 0: none) and the last pre-exam's PD (NaN: none),
    each with a standard deviation growing with its age (s0 / s_pre at age 0, drift v per update); their precision-
    weighted mean and its standard deviation. Returns (D_fused, sd_fused, seen)."""
    D, T, PD, PT = (np.asarray(x, np.float64) for x in (D, T, PD, PT))
    sd = np.sqrt(s0 ** 2 + v * np.maximum(now - T, 0.0))
    sp = np.sqrt(s_pre ** 2 + v * np.maximum(now - np.nan_to_num(PT), 0.0))
    pr = np.where(D >= 0, sd ** -2, 0.0)
    pp = np.where(np.isfinite(PD), sp ** -2, 0.0)
    prec = np.maximum(pr + pp, 1e-12)
    Df = (pr * np.where(D >= 0, D, 0.0) + pp * np.nan_to_num(PD)) / prec
    return Df, prec ** -0.5, (pr + pp) > 0


def fused_priority_weights(D, T, PD, PT, now, s0, v, s_pre):
    """priority_weights on the fused margin: exp(-z^2 / 2) / sd, z = (1 - D) / sd, for clips with any measurement and
    z <= 3."""
    Df, sdf, seen = fused_margin(D, T, PD, PT, now, s0, v, s_pre)
    z = (1.0 - Df) / sdf
    return np.where(seen & (z <= 3.0), np.exp(-0.5 * z ** 2) / sdf, 0.0)


def pre_exam_todo(Df, seen_pre, clip_ids, n_round, rot, near):
    """The clips a pre-exam round plays: all of them until each has a pre-exam score, then those with a fused margin
    >= near plus the rotation slice clip_id % rot == n_round % rot."""
    clip_ids = np.asarray(clip_ids)
    if not np.all(seen_pre):
        return clip_ids
    return clip_ids[(np.asarray(Df) >= near) | ((clip_ids % rot) == (n_round % rot))]


def pre_exam_scan(danger, frames, last, start_frames):
    """Per clip, from a pre-exam's per-step danger ratio (steps, B) and reference frames after each step (steps, B),
    the clip's last frame (B,): the max danger over the alive steps, the first failure frame (-1: none) and the frame
    of the max (alive until the clip end or the first step with danger >= 1)."""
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


def init_device(n_cols, n_clips, queue):
    """The device side's exam state (core.collector): per column (on, clip, running max danger), the live exam column
    count k and update it, the clip queue and its pointer, the per-clip exam table (slot n_clips: a dump slot) with
    margin d (-1: never examined), failures in a row kf, update t and failure frame ff (-1 passed, -2 never), and the
    finished / failed exam counts since the last refresh."""
    return dict(on=jnp.zeros(n_cols, bool), clip=jnp.zeros(n_cols, jnp.int32), run=jnp.zeros(n_cols, jnp.float32),
                k=jnp.int32(0), it=jnp.int32(0), queue=jnp.zeros(queue, jnp.int32), qptr=jnp.int32(0),
                d=jnp.full(n_clips + 1, -1.0, jnp.float32), kf=jnp.zeros(n_clips + 1, jnp.int32),
                t=jnp.zeros(n_clips + 1, jnp.float32), ff=jnp.full(n_clips + 1, -2, jnp.int32),
                ends=jnp.float32(0.0), fails=jnp.float32(0.0))


class ExamScheduler:
    """Host state of the exams: the share schedule, the queue / frontier refresh, the pre-exam hook.

    space: the library reset space; cfg: SamplerConfig (cfg.exams); n_cols: collector envs; seed: run seed."""

    def __init__(self, space, cfg, n_cols, seed):
        self.cfg, self.E, self.nc = cfg, cfg.exams, n_cols
        self.starts = np.asarray(space.clip_starts)
        self.lasts = self.starts + np.asarray(space.clip_lengths) - 1
        self.n_clips = len(self.starts)
        self.bin_size = int(space.bin_size)
        self.n_bins = -(-int(space.n) // self.bin_size)
        self.bin_clip = clip_of_bins(self.starts, self.n_bins, self.bin_size)
        self.rng = np.random.default_rng(seed + 91)
        self.k, self.last, self.log = 0, -10 ** 9, None
        self.PD = np.full(self.n_clips, np.nan)  # pre-exams: max danger ratio (NaN: none), update, failure frame
        self.PT = np.full(self.n_clips, np.nan)
        self.PF = np.full(self.n_clips, -2, np.int64)
        self.s_pre = None  # pre-exams on (enable_pre_exam): the pre-exam score's noise as a margin estimate

    def init_device(self):
        return init_device(self.nc, self.n_clips, self.E.queue)

    def enable_pre_exam(self, s_pre):
        """Pre-exams are configured (call once at setup, before the first update): from then on the exam priority is
        the fused margin of the exams and the pre-exams (fused_priority_weights; clips without any pre-exam score
        keep their exam margin), and a clip without an exam takes its pre-exam failure frame for the frontier.
        s_pre: the pre-exam score's noise as a margin estimate (the reference recipe: 0.2)."""
        self.s_pre = float(s_pre)

    def set_pre_exam(self, it, clip_ids, danger, fail_frame):
        """The pre-exam hook: clips `clip_ids` were played from their first frame at update `it`; danger = each clip's
        max danger ratio over its alive steps (>= 1: failed), fail_frame = its first failure frame as a global
        reference frame (-1: none); see pre_exam_scan. Needs enable_pre_exam first."""
        assert self.s_pre is not None, "ExamScheduler.set_pre_exam: call enable_pre_exam at setup"
        c = np.asarray(clip_ids)
        self.PD[c], self.PF[c], self.PT[c] = np.asarray(danger), np.asarray(fail_frame), float(it)

    def pre_exam_hook(self, get_ex, s_pre):
        """The hook object core.wm_play.PreExams calls (enables the fusion): pre-exams run once exams have started,
        replay clips by the fused margin of this scheduler's exam table (get_ex() -> the current device exam state)
        and the pre-exams, and report back through set_pre_exam."""
        self.enable_pre_exam(s_pre)
        sched = self

        class Hook:
            def pre_exam_active(self, it):
                return sched.k > 0

            def pre_exam_margin(self, it):
                return sched.fused(it, get_ex())[0]

            def set_pre_exam(self, clip_ids, danger, failed, update):
                sched.set_pre_exam(update, clip_ids, danger, failed)

        return Hook()

    def fused(self, it, ex):
        """(D_fused, sd, seen) of every clip from the device exam table `ex` and the pre-exams (for pre_exam_todo)."""
        h = jax.device_get({k: ex[k] for k in ("d", "t")})
        return fused_margin(h["d"][:self.n_clips], h["t"][:self.n_clips], self.PD, self.PT, float(it), self.E.s0,
                            self.E.v, self.s_pre)

    def step(self, it, ex, hard_bin_w):
        """Before an update's collector steps: the exam column count and every `every` updates (and at the first exam
        update) the queue and the frontier from the device's exam table. hard_bin_w: () -> the reset sampler's
        return-softmax weights per bin (training failure). Returns (ex, frontier masses or None, log record or None)."""
        E = self.E
        k_new = int(round(exam_frac_at(it, E.frac) * self.nc))
        front, rec = None, None
        if k_new > 0 and (self.k == 0 or it - self.last >= E.every):
            h = jax.device_get({k: ex[k] for k in ("d", "t", "ff", "on", "clip", "qptr", "ends", "fails")})
            C = self.n_clips
            D, T, FF = h["d"][:C], h["t"][:C], h["ff"][:C]
            if self.s_pre is not None:
                wp = fused_priority_weights(D, T, self.PD, self.PT, float(it), E.s0, E.v, self.s_pre)
                FF = np.where(FF >= -1, FF, self.PF)
            else:
                wp = priority_weights(D, T, float(it), E.s0, E.v)
            prior = clip_prior(np.asarray(jax.device_get(hard_bin_w())), self.bin_clip, C)
            q, cnt = exam_queue(self.rng, wp, prior, C, E.queue, tuple(E.mix), h["clip"][h["on"]])
            ex = {**ex, "queue": jnp.asarray(q), "qptr": jnp.int32(0), "ends": jnp.float32(0.0),
                  "fails": jnp.float32(0.0)}
            nf = 0
            if E.frontier_share > 0:
                front, nf = frontier_masses(FF, self.starts, self.lasts, self.n_bins, self.bin_size, E.frontier_win)
            seen = D >= 0
            rec = dict(exam_k=k_new, exam_ends=int(h["ends"]), exam_fails=int(h["fails"]), exam_seen=int(seen.sum()),
                       exam_failing=int((FF >= 0).sum()), exam_near=int(((D >= 0.8) & (D < 1.0)).sum()),
                       exam_src=[int(x) for x in cnt], exam_qused=int(h["qptr"]),
                       exam_qwrap=int(h["qptr"]) > E.queue, front_clips=int(nf))
            self.log = rec
            self.last = it
        ex = {**ex, "k": jnp.int32(k_new), "it": jnp.int32(it)}
        self.k = k_new
        return ex, front, rec
