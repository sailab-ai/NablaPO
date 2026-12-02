"""Evaluation-guided resets over a library reset space: every few updates, deterministic probe rollouts of the
evaluated policy start shortly before tiles that cover every clip; the bins in the window before each probe's fall
collect a (decaying) count, and a share of the reset probability goes to them. Host side; the probe rollout itself is
a compiled function supplied by the caller."""

import numpy as np


class EvalGuidedResets:
    def __init__(self, space, cfg, n_probes, seed):
        assert space.kind == "library", "evaluation-guided resets need a library reset space"
        self.cfg, self.n = cfg, n_probes
        starts = np.asarray(space.clip_starts)
        lasts = starts + np.asarray(space.clip_lengths) - 1
        tiles, tclip = [], []
        for c, (s0, l0) in enumerate(zip(starts, lasts)):
            for f in range(int(s0), int(l0), cfg.probe_tile):
                tiles.append(f)
                tclip.append(c)
        self.tiles, self.tclip, self.starts = np.asarray(tiles), np.asarray(tclip), starts
        self.steps = cfg.probe_tile + cfg.probe_lead[1]
        self.bin_size = space.bin_size
        self.bins = np.arange(space.n) // space.bin_size
        self.valid = np.asarray(space.valid, np.float64)
        self.cnt = np.zeros(int(self.bins.max()) + 1)
        self.rng = np.random.default_rng(seed + 77)
        self.rng.permutation(len(tiles))  # the fixed tile order of the failure-set variant (kept for its RNG stream)
        self.focus = None

    def due(self, it):
        c = self.cfg
        return it >= c.probe_start and (it - c.probe_start) % c.probe_every == 0

    def sweep(self, probe_fn):
        """probe_fn(start frames (n,)) -> (alive steps (n,), fell (n,)); updates the counts and the focus
        distribution over frames. Returns a log record."""
        c = self.cfg
        sel = np.resize(self.rng.permutation(len(self.tiles)), self.n)
        lead = self.rng.integers(c.probe_lead[0], c.probe_lead[1] + 1, self.n)
        cstart = self.starts[self.tclip[sel]]
        f0 = np.maximum(self.tiles[sel] - lead, cstart).astype(np.int32)
        nal, fail = probe_fn(f0)
        nal, fail = np.asarray(nal), np.asarray(fail)
        self.cnt *= c.probe_decay
        for i in np.nonzero(fail)[0]:
            ff, cs = int(f0[i] + nal[i]), int(cstart[i])
            for b in {max(ff - k * self.bin_size, cs) // self.bin_size for k in range(c.probe_window)}:
                self.cnt[b] += 1.0
        tot = self.cnt.sum()
        if tot > 0:
            w = self.cnt / tot
            bc = np.bincount(self.bins, weights=self.valid, minlength=len(self.cnt))
            pf = np.where(self.valid > 0, w[self.bins] / np.maximum(bc[self.bins], 1.0), 0.0)
            self.focus = (pf / pf.sum()).astype(np.float32)
        return {"probe_fails": int(fail.sum()), "probe_starts": self.n, "probe_bins": int((self.cnt > 1e-3).sum())}

    def state_dict(self):
        return {"cnt": self.cnt.copy()}
