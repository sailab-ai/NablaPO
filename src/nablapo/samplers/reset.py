"""Reset samplers over a library reset space (frames of clips grouped in bins): uniform and return-weighted (std).

State (a dict of arrays, checkpointed): "stat" (per bin running statistic) and "past" (per bin slowly moving weight).
probs() and update() run inside jit."""

import jax
import jax.numpy as jnp
import numpy as np


class BinResetSampler:
    """uniform: the uniform part only; std: mix[0] x uniform + mix[1] x softmax(-T G_b / G_max) + mix[2] x past."""

    def __init__(self, space, cfg):
        assert space.kind == "library", "bin reset samplers need a library reset space"
        self.cfg = cfg
        valid = np.asarray(space.valid, bool)
        bins = np.arange(space.n) // space.bin_size
        self.n_bins = int(bins.max()) + 1
        self.bins = jnp.asarray(bins)
        self.valid = jnp.asarray(valid, jnp.float32)
        self.bin_count = jnp.zeros(self.n_bins).at[self.bins].add(self.valid)
        self._count0 = np.bincount(bins[valid], minlength=self.n_bins).astype(np.float32)

    def init(self):
        c = self._count0 > 0
        return {"stat": jnp.ones(self.n_bins), "past": jnp.asarray(c, jnp.float32) / max(c.sum(), 1)}

    def _weights(self, stat):
        bc = self.bin_count
        w = jnp.where(bc > 0, jax.nn.softmax(jnp.where(bc > 0, -self.cfg.temperature * stat, -1e9)), 0.0)
        return w / w.sum()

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

    def update(self, st, index, value):
        """index: reset-space indices of visited states; value: their normalised discounted return (std)."""
        if self.cfg.reset == "uniform":
            return st
        b = self.bins[index.reshape(-1)]
        s = jnp.zeros(self.n_bins).at[b].add(value.reshape(-1))
        c = jnp.zeros(self.n_bins).at[b].add(1.0)
        r = self.cfg.stat_rate
        stat = jnp.where(c > 0, (1 - r) * st["stat"] + r * s / jnp.maximum(c, 1.0), st["stat"])
        p = self.cfg.past_rate
        return {"stat": stat, "past": (1 - p) * st["past"] + p * self._weights(stat)}


def make(space, cfg):
    return BinResetSampler(space, cfg)
