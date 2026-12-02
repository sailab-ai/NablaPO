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
        self.perm = self.rng.permutation(len(tiles))  # the fixed tile order of the failure-set mode (probe_reprobe)
        self.fails, self.ptr = {}, 0  # failure-set mode: {tile: (fall frame, clip start)}, position in self.perm
        self.focus = None  # sampler.draw = frames: the focus distribution over frames
        self.bin_focus = None  # sampler.draw = bins: (focus over bins, share), the share 0 for an empty failure set
        self.has_bin = np.bincount(self.bins, weights=self.valid, minlength=len(self.cnt)) > 0

    def due(self, it):
        c = self.cfg
        return it >= c.probe_start and (it - c.probe_start) % c.probe_every == 0

    def sweep(self, probe_fn, draw="frames"):
        """probe_fn(start frames (n,)) -> (alive steps (n,), fell (n,)); updates the counts and the focus
        distribution (over frames, or with draw = bins over bins in self.bin_focus). Returns a log record."""
        c = self.cfg
        reprobe = c.probe_reprobe > 0
        if not reprobe:
            sel = np.resize(self.rng.permutation(len(self.tiles)), self.n)
        else:  # the failure set first (up to probe_reprobe of the probes), then new tiles in the fixed cyclic order
            known = np.fromiter(self.fails.keys(), np.int64, len(self.fails))
            n_re = min(len(known), int(c.probe_reprobe * self.n))
            re_ = self.rng.choice(known, n_re, replace=False) if n_re else np.zeros(0, np.int64)
            idx = (self.ptr + np.arange(self.n - n_re)) % len(self.perm)
            self.ptr = int((self.ptr + self.n - n_re) % len(self.perm))
            sel = np.concatenate([re_, self.perm[idx]])
        lead = self.rng.integers(c.probe_lead[0], c.probe_lead[1] + 1, self.n)
        cstart = self.starts[self.tclip[sel]]
        f0 = np.maximum(self.tiles[sel] - lead, cstart).astype(np.int32)
        nal, fail = probe_fn(f0)
        nal, fail = np.asarray(nal), np.asarray(fail)
        if not reprobe:
            self.cnt *= c.probe_decay
            falls = [(int(f0[i] + nal[i]), int(cstart[i])) for i in np.nonzero(fail)[0]]
        else:
            for i, t_ in enumerate(sel):
                if fail[i]:
                    self.fails[int(t_)] = (int(f0[i] + nal[i]), int(cstart[i]))
                else:
                    self.fails.pop(int(t_), None)
            self.cnt[:] = 0.0
            falls = list(self.fails.values())
        for ff, cs in falls:
            for b in {max(ff - k * self.bin_size, cs) // self.bin_size for k in range(c.probe_window)}:
                self.cnt[b] += 1.0
        tot = self.cnt.sum()
        if draw == "bins":
            w = np.where(self.has_bin, self.cnt, 0.0)
            self.bin_focus = ((w / max(w.sum(), 1e-12)).astype(np.float32), c.probe_share) if tot > 0 else \
                (None if self.bin_focus is None else self.bin_focus[0], 0.0)
        elif tot > 0:
            w = self.cnt / tot
            bc = np.bincount(self.bins, weights=self.valid, minlength=len(self.cnt))
            pf = np.where(self.valid > 0, w[self.bins] / np.maximum(bc[self.bins], 1.0), 0.0)
            self.focus = (pf / pf.sum()).astype(np.float32)
        rec = {"probe_fails": int(fail.sum()), "probe_starts": self.n, "probe_bins": int((self.cnt > 1e-3).sum())}
        if reprobe:
            rec["probe_set"] = len(self.fails)
        return rec

    def state_dict(self):
        return {"cnt": self.cnt.copy()}
