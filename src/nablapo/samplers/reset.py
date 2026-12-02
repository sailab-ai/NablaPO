"""Reset samplers over a library reset space (frames of clips grouped in bins): uniform and return-weighted (std).

State (a dict of arrays, checkpointed): "stat" (per bin running statistic) and "past" (per bin slowly moving weight).
probs() and update() run inside jit.

Two draws (sampler.draw):
  - frames: probs(st) is a per-frame distribution for one jax.random.choice over all frames (a float32 cumulative sum:
    fine for LAFAN1, biased beyond ~1M frames);
  - bins: bin_probs(st, aux) is the distribution at bin level in blocks of BLOCK bins and sample_bin_frames draws a
    block, a bin in it and uniformly one valid frame of the bin (exact up to float32 rounding of the masses). aux holds
    the per-bin valid-frame counts and the host-set masses that enter at bin level: the evaluation-guided focus
    ("focus", "fshare") and the exams' frontier ("front", "front_share")."""

import jax
import jax.numpy as jnp
import numpy as np

BLOCK = 1024  # bins per block of the two-level draw (sampler.draw = bins)


class BinResetSampler:
    """uniform: the uniform part only; std: mix[0] x uniform + mix[1] x softmax(-T G_b / G_max) + mix[2] x past."""

    def __init__(self, space, cfg):
        assert space.kind == "library", "bin reset samplers need a library reset space"
        self.cfg = cfg
        valid = np.asarray(space.valid, bool)
        self.bin_size = int(space.bin_size)
        if cfg.draw == "bins":  # per-bin counts only: no per-frame arrays in compiled code
            self.n_bins = -(-int(space.n) // self.bin_size)
            self._count0 = np.pad(valid, (0, self.n_bins * self.bin_size - len(valid))).reshape(
                self.n_bins, self.bin_size).sum(1).astype(np.float32)
            self.bin_count = None  # bins mode: aux["bin_count"]
            return
        bins = np.arange(space.n) // space.bin_size
        self.n_bins = int(bins.max()) + 1
        self.bins = jnp.asarray(bins)
        self.valid = jnp.asarray(valid, jnp.float32)
        self.bin_count = jnp.zeros(self.n_bins).at[self.bins].add(self.valid)
        self._count0 = np.bincount(bins[valid], minlength=self.n_bins).astype(np.float32)

    def init(self):
        c = self._count0 > 0
        return {"stat": jnp.ones(self.n_bins), "past": jnp.asarray(c, jnp.float32) / max(c.sum(), 1)}

    def init_aux(self, focus=False, front=False):
        """bins draw: the per-bin arrays passed to bin_probs (fixed pytree: the host changes only the values)."""
        aux = {"bin_count": jnp.asarray(self._count0)}
        if focus:
            aux["focus"], aux["fshare"] = jnp.zeros(self.n_bins, jnp.float32), jnp.float32(0.0)
        if front:
            aux["front"], aux["front_share"] = jnp.zeros(self.n_bins, jnp.float32), jnp.float32(0.0)
        return aux

    def _weights(self, stat, bc=None):
        bc = self.bin_count if bc is None else bc
        if self.cfg.hard_floor_q > 0:  # sampler.hard_floor_q (unvisited bins keep their stat 1)
            stat = jnp.maximum(stat, jnp.nanquantile(jnp.where(bc > 0, stat, jnp.nan), self.cfg.hard_floor_q))
        w = jnp.where(bc > 0, jax.nn.softmax(jnp.where(bc > 0, -self.cfg.temperature * stat, -1e9)), 0.0)
        return w / w.sum()

    def hard_weights(self, st, aux=None):
        """The return-softmax part per bin (the training-failure weight of the exam clip choice)."""
        return self._weights(st["stat"], None if aux is None else aux["bin_count"])

    def probs(self, st):
        bc, bins, valid = self.bin_count, self.bins, self.valid
        per_frame = lambda w: jnp.where(valid > 0, w[bins] / jnp.maximum(bc[bins], 1), 0.0)  # noqa: E731
        if self.cfg.uniform_over == "bins":
            uni = per_frame(jnp.where(bc > 0, 1.0, 0.0) / jnp.sum(bc > 0))
        else:
            uni = valid / valid.sum()
        if self.cfg.reset == "uniform":
            return uni
        m = self.cfg.mix
        return m[0] * uni + m[1] * per_frame(self._weights(st["stat"])) + m[2] * per_frame(st["past"] / st["past"].sum())

    def bin_masses(self, st, aux):
        """The reset distribution summed per bin (n_bins,), zero for bins without valid frames; then the focus and the
        frontier masses mixed in at their shares."""
        bc = aux["bin_count"]
        has = bc > 0
        uni = jnp.where(has, 1.0, 0.0) / jnp.sum(has) if self.cfg.uniform_over == "bins" else bc / jnp.sum(bc)
        if self.cfg.reset == "uniform":
            m = uni
        else:
            mx = self.cfg.mix
            m = mx[0] * uni + mx[1] * self._weights(st["stat"], bc) + mx[2] * (st["past"] / st["past"].sum())
        m = jnp.where(has, m, 0.0)
        if "focus" in aux:
            m = (1.0 - aux["fshare"]) * m + aux["fshare"] * aux["focus"]
        if "front" in aux:
            m = (1.0 - aux["front_share"]) * m + aux["front_share"] * aux["front"]
        return m

    def bin_probs(self, st, aux):
        """bin_masses in blocks of BLOCK bins: dict(block (n_blk,) block masses, cum (n_blk, BLOCK) normalised
        cumulative masses within each block, fix (n_blk, BLOCK) / bfix (n_blk,) each slot, or for a zero-mass one the
        nearest positive one, so float rounding never lands on a bin without valid frames)."""
        m = self.bin_masses(st, aux)
        n_blk = -(-m.shape[0] // BLOCK)
        p = jnp.pad(m, (0, n_blk * BLOCK - m.shape[0])).reshape(n_blk, BLOCK)
        cum = jnp.cumsum(p, 1)
        blk = p.sum(1)
        return dict(block=blk, cum=cum / jnp.maximum(cum[:, -1:], 1e-30), fix=nearest_positive(p > 0),
                    bfix=nearest_positive(blk > 0))

    def update(self, st, index, value):
        """index: reset-space indices of visited states; value: their normalised discounted return (std)."""
        if self.cfg.reset == "uniform":
            return st
        idx = index.reshape(-1)
        b = idx // self.bin_size if self.cfg.draw == "bins" else self.bins[idx]
        s = jnp.zeros(self.n_bins).at[b].add(value.reshape(-1))
        c = jnp.zeros(self.n_bins).at[b].add(1.0)
        r = self.cfg.stat_rate
        stat = jnp.where(c > 0, (1 - r) * st["stat"] + r * s / jnp.maximum(c, 1.0), st["stat"])
        p = self.cfg.past_rate
        bc = jnp.asarray(self._count0) if self.cfg.draw == "bins" else None
        return {"stat": stat, "past": (1 - p) * st["past"] + p * self._weights(stat, bc)}


def nearest_positive(pos):
    """Along the last axis: each slot where pos, else the nearest earlier slot with pos, else the nearest later one."""
    n_ = pos.shape[-1]
    i = jnp.broadcast_to(jnp.arange(n_, dtype=jnp.int32), pos.shape)
    prev = jax.lax.cummax(jnp.where(pos, i, -1), axis=pos.ndim - 1)
    nxt = jax.lax.cummin(jnp.where(pos, i, n_), axis=pos.ndim - 1, reverse=True)
    return jnp.minimum(jnp.where(pos, i, jnp.where(prev >= 0, prev, nxt)), n_ - 1)


def sample_bin_frames(key, P, valid, bin_size, size):
    """size reset frames from bin_probs' distribution P: a block (jax.random.choice over the block masses), a bin in it
    (the block's cumulative masses against a uniform), then uniformly one of the bin's valid frames (valid (n,) bool)."""
    k1, k2, k3 = jax.random.split(key, 3)
    blk = P["bfix"][jax.random.choice(k1, P["block"].shape[0], (size,), p=P["block"])]
    j = jnp.sum(P["cum"][blk] <= jax.random.uniform(k2, (size,))[:, None], -1)
    b = blk * BLOCK + P["fix"][blk, jnp.minimum(j, BLOCK - 1)]
    nf = valid.shape[0]
    fr = b[:, None] * bin_size + jnp.arange(bin_size, dtype=b.dtype)[None, :]
    ok = (fr < nf) & valid[jnp.minimum(fr, nf - 1)]
    cnt = jnp.sum(ok, -1)
    r = jnp.minimum(jnp.floor(jax.random.uniform(k3, (size,)) * cnt).astype(jnp.int32), cnt - 1)
    pick = jnp.argmax(jnp.cumsum(ok, -1) > r[:, None], -1)
    return jnp.take_along_axis(fr, pick[:, None], -1)[:, 0].astype(jnp.int32)


def make(space, cfg):
    return BinResetSampler(space, cfg)
