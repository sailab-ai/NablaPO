"""The basic terrain generator: lanes of flat ground, rough ground and stairs over a grid of levels.

Tile (c, l) of type row c and level l covers x in [l L, (l + 1) L], y in [c W - W / 2, c W + W / 2]; its local frame
has the origin (l L, c W, 0) and x along the lane. Every tile is a flat start pad, an obstacle zone and a flat end pad
(each pad `pad` long); the end pad of level l is the start pad of level l + 1. The level's parameter runs linearly from
the type's range start at level 0 to its end at the last level.

  flat    nothing (parameter 0)
  rough   bumps on a 0.2 m lattice, bilinear in between, faded out over 0.5 m towards the pads (a heightfield with
          hf_res sample spacing); parameter: peak amplitude [m]
  stairs  `stair_steps` risers up, a landing, the same down (boxes); parameter: riser height [m], tread stair_tread [m]

Ground is a slab box 1 m thick with its top at z = 0. With box_sink > 0, obstacle boxes reach box_sink below the ground
they stand on, so no two boxes share a face; each stair box spans from its riser up to the matching riser down and
from box_sink below the ground to its tread (nested boxes, the highest box over every x is that x's tread). A flat
tile outside the grid (row -1, the nursery) is where start poses are settled. Only NumPy is needed.
"""

from dataclasses import dataclass

import numpy as np

from .hooks import register_source
from .source import Geometry, TerrainSource, box_row

TYPES = ("flat", "rough", "stairs")
SLAB = 1.0
HF_BASE = 0.5
NURSERY_ROW = -1
ROUGH_LATTICE = 0.2


@dataclass(frozen=True)
class GeneratorConfig:
    types: tuple = TYPES
    levels: int = 10
    length: float = 8.0
    width: float = 4.0
    pad: float = 2.0
    hf_res: float = 0.1
    seed: int = 0
    rough_range: tuple = (0.02, 0.10)
    stairs_range: tuple = (0.05, 0.23)
    stair_tread: float = 0.30
    stair_steps: int = 5
    box_sink: float = 0.05

    def __post_init__(self):
        bad = [t for t in self.types if t not in TYPES]
        if bad:
            raise ValueError(f"terrain types {bad}: the basic generator has {', '.join(TYPES)}")
        if self.levels < 1 or not self.types:
            raise ValueError("a terrain needs at least one type and one level")
        zone = self.length - 2 * self.pad
        if zone < 2 * self.stair_steps * self.stair_tread + 1e-9:
            raise ValueError(f"obstacle zone {zone:.2f} m: the stairs need {2 * self.stair_steps * self.stair_tread:.2f} m")

    def param(self, name, level):
        lo, hi = {"flat": (0.0, 0.0), "rough": self.rough_range, "stairs": self.stairs_range}[name]
        return lo + (hi - lo) * level / max(self.levels - 1, 1)


def _hfield(x0, yc, cfg, z_of):
    ncol, nrow = int(round(cfg.length / cfg.hf_res)) + 1, int(round(cfg.width / cfg.hf_res)) + 1
    xs, ys = np.linspace(0.0, cfg.length, ncol), np.linspace(-0.5 * cfg.width, 0.5 * cfg.width, nrow)
    z = z_of(xs[None, :], ys[:, None]) + np.zeros((nrow, ncol))
    zmin, zmax = float(z.min()), float(z.max())
    span = max(zmax - zmin, 1e-3)
    head = [x0 + 0.5 * cfg.length, yc, zmin, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.5 * cfg.length,
            0.5 * cfg.width, span, HF_BASE]
    return head, (nrow, ncol), ((z - zmin) / span).reshape(-1)


def _pad_mask(x, cfg, blend=0.5):
    return np.clip((x - cfg.pad) / blend, 0.0, 1.0) * np.clip((cfg.length - cfg.pad - x) / blend, 0.0, 1.0)


class BasicGenerator(TerrainSource):
    """The basic generator of a GeneratorConfig (deterministic in its seed)."""

    def __init__(self, cfg: GeneratorConfig = GeneratorConfig()):
        self.cfg = cfg
        self.types, self.levels = tuple(cfg.types), int(cfg.levels)
        self.tile_length = float(cfg.length)
        self.spawn_x = 0.45 * cfg.pad
        self.finish_x = cfg.length - cfg.pad + 0.4
        self.half_width = 0.5 * cfg.width
        self.nursery = np.array([0.0, NURSERY_ROW * cfg.width, 0.0])
        self.origin = np.zeros((len(cfg.types), cfg.levels, 3))
        self.params = np.zeros((len(cfg.types), cfg.levels))
        for c, name in enumerate(cfg.types):
            for lv in range(cfg.levels):
                self.origin[c, lv] = (lv * cfg.length, c * cfg.width, 0.0)
                self.params[c, lv] = cfg.param(name, lv)
        self._geom = self._build()

    def geometry(self):
        return self._geom

    def _build(self):
        cfg = self.cfg
        rng = np.random.default_rng(cfg.seed)
        L, W, P = cfg.length, cfg.width, cfg.pad
        boxes, tiles, heads, ints, data = [], [], [], [], []
        adr = 0
        zb = -cfg.box_sink
        for c, name in enumerate(cfg.types):
            for lv in range(cfg.levels):
                x0, yc = lv * L, c * W
                y0, y1 = yc - 0.5 * W, yc + 0.5 * W
                p = self.params[c, lv]
                if name == "rough":
                    st = ROUGH_LATTICE
                    gx, gy = int(round(L / st)) + 2, int(round(W / st)) + 2
                    lat = rng.uniform(-p, p, (gy, gx))

                    def z_of(x, y, lat=lat):
                        fx, fy = np.broadcast_arrays(x / st, (y + 0.5 * W) / st)
                        ix, iy = np.floor(fx).astype(int), np.floor(fy).astype(int)
                        tx, ty = fx - ix, fy - iy
                        v = ((1 - ty) * ((1 - tx) * lat[iy, ix] + tx * lat[iy, ix + 1])
                             + ty * ((1 - tx) * lat[iy + 1, ix] + tx * lat[iy + 1, ix + 1]))
                        return v * _pad_mask(x, cfg)
                    head, (nrow, ncol), d = _hfield(x0, yc, cfg, z_of)
                    heads.append(head)
                    ints.append([nrow, ncol, adr, 0])
                    data.append(d)
                    adr += nrow * ncol
                    continue
                boxes.append(box_row(x0, x0 + L, y0, y1, -SLAB, 0.0))
                tiles.append((c, lv))
                if name == "stairs":
                    a0, b0, t = P, L - P, cfg.stair_tread
                    for k in range(cfg.stair_steps):
                        boxes.append(box_row(x0 + a0 + k * t, x0 + b0 - k * t, y0, y1,
                                             zb if cfg.box_sink > 0 else k * p, (k + 1) * p))
                        tiles.append((c, lv))
        n = self.nursery
        boxes.append(box_row(0.0, L, n[1] - 0.5 * W, n[1] + 0.5 * W, -SLAB, 0.0))
        tiles.append((NURSERY_ROW, 0))
        return Geometry(boxes=np.asarray(boxes), hf_head=np.asarray(heads).reshape(-1, 16),
                        hf_int=np.asarray(ints).reshape(-1, 4),
                        hf_data=np.concatenate(data) if data else np.zeros(0), box_tile=np.asarray(tiles))


def basic_source(cfg):
    """The basic generator of the task config."""
    return BasicGenerator(GeneratorConfig(
        types=tuple(cfg.types), levels=int(cfg.levels), length=float(cfg.tile_length), width=float(cfg.tile_width),
        pad=float(cfg.pad), seed=int(cfg.seed), rough_range=tuple(cfg.rough_range),
        stairs_range=tuple(cfg.stairs_range), stair_tread=float(cfg.stair_tread), stair_steps=int(cfg.stair_steps),
        box_sink=float(cfg.box_sink)))


register_source("basic", basic_source)
