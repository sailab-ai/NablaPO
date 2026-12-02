"""Exteroception of the terrain family: height queries and the height scan.

A height query returns the top surface z below world points and its slope (no gradient); the backend is NablaEngine's
terrain rays (task.heights = "engine", GPU) or the source's own JAX surface (task.heights = "source", any device). A
gradient rule then gives the heights their derivative with respect to the query points:

  first_order   z + slope . (p - stop_gradient(p))   (the slope of the surface hit; zero on flat tops)
  none          stop_gradient(z)

The height scan (a Component) senses, in one height query per batch, a grid of points in the base's heading frame
(16 x 9 at 0.1 m: x from -0.3 to 1.2 m, y from -0.4 to 0.4 m) and four points ahead of each sole (0.04, 0.10, 0.16,
0.24 m along the heading). It stores the grid's heights ("scan") and per foot the ground under the sole and the highest
ground ahead of it ("gfoot"). Its goal and critic features are clip(scan - z_base + z_stand, -1, 1) x 2.
"""

import jax
import jax.numpy as jnp
import numpy as np

from ..api import Segment
from .hooks import Component

SCAN_X = tuple(round(-0.3 + 0.1 * i, 2) for i in range(16))
SCAN_Y = tuple(round(-0.4 + 0.1 * i, 2) for i in range(9))
SCAN_SCALE = 2.0
FOOT_AHEAD = (0.04, 0.10, 0.16, 0.24)
Z_TOP, FLOOR = 8.0, -4.0
GRAD_RULES = ("first_order", "none")


def with_grad(z, slope, pts, rule):
    """Heights z (M,) with the gradient rule `rule` with respect to the query points pts (M, 2)."""
    if rule == "first_order":
        return jax.lax.stop_gradient(z) + jnp.sum((pts - jax.lax.stop_gradient(pts)) * jax.lax.stop_gradient(slope),
                                                  -1)
    assert rule == "none", rule
    return jax.lax.stop_gradient(z)


def engine_heights(xy, sensor_rays=False):
    """(z (M,), slope (M, 2)) from NablaEngine's terrain rays: one vertical ray per point from Z_TOP, FLOOR where
    nothing is hit, the slope from the hit normal of a surface facing up (else 0). sensor_rays: the sensor scene of
    nablaengine.sensors.jax_rays (set up by the task when it differs from the collision scene) instead of the
    terrain build's rays."""
    M = xy.shape[0]
    xy = jax.lax.stop_gradient(xy)
    pos = jnp.concatenate([xy, jnp.full((M, 1), Z_TOP, xy.dtype)], 1)
    rot = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), (M, 3, 3))
    off, dirs = np.zeros((1, 3), np.float32), np.asarray([[0.0, 0.0, -1.0]], np.float32)
    if sensor_rays:
        from nablaengine.sensors import jax_rays
        dist, _, n = jax_rays.cast(pos, rot, off, dirs, max_distance=Z_TOP - FLOOR, cone_cs=jax_rays.cone(dirs, off),
                                   robot=False, backend="software")
        dist, n = dist[:, 0], n[:, 0]
    else:
        from nablaengine import jax_ffi
        r = jax_ffi.raycast(pos, rot, jnp.asarray(off), jnp.asarray(dirs), alignment="world",
                            max_distance=Z_TOP - FLOOR)
        dist, n = r["distances"][:, 0], r["normals_w"][:, 0]
    hit = dist >= 0
    z = jnp.where(hit, Z_TOP - dist, FLOOR)
    up = hit & (n[:, 2] > 0.2)
    slope = jnp.where(up[:, None], -n[:, :2] / jnp.maximum(n[:, 2:3], 0.2), 0.0)
    return jax.lax.stop_gradient(z), jax.lax.stop_gradient(slope)


class HeightScan(Component):
    name = "scan"

    def __init__(self, cfg):
        assert cfg.scan_grad in GRAD_RULES and cfg.foot_grad in GRAD_RULES
        self.scan_grad, self.foot_grad = cfg.scan_grad, cfg.foot_grad
        gx, gy = np.meshgrid(np.asarray(SCAN_X), np.asarray(SCAN_Y), indexing="ij")
        self.off = np.stack([gx.reshape(-1), gy.reshape(-1)], -1).astype(np.float32)  # (NSCAN, 2), x major
        self.n = len(self.off)
        near = (np.abs(gx.reshape(-1)) <= 0.2 + 1e-6) & (np.abs(gy.reshape(-1)) <= 0.2 + 1e-6)
        self.near = np.flatnonzero(near)
        self.foot_off = np.asarray(FOOT_AHEAD, np.float32)
        seg = Segment("height_scan", self.n, SCAN_SCALE, 0.0, "terrain height below a 16 x 9 grid (0.1 m, x -0.3 to "
                      "1.2 m, y -0.4 to 0.4 m, heading frame) relative to the standing base height, clipped to +-1 m")
        self.goal_segments = (seg,)
        self.critic_segments = (seg,)

    def fields(self, env):
        return {"scan": jnp.zeros(self.n), "gfoot": jnp.zeros((2, 2))}

    def points(self, env, qpos, xpos):
        """World xy of the scan grid (B, NSCAN, 2) and of the sole points (B, 2, 4, 2)."""
        yaw = env.yaw(qpos)
        c, s = jnp.cos(yaw), jnp.sin(yaw)
        so = jnp.asarray(self.off)
        px = qpos[:, 0:1] + c[:, None] * so[None, :, 0] - s[:, None] * so[None, :, 1]
        py = qpos[:, 1:2] + s[:, None] * so[None, :, 0] + c[:, None] * so[None, :, 1]
        feet = xpos[:, env.feet]
        fo = jnp.asarray(self.foot_off)
        fx = feet[:, :, 0:1] + c[:, None, None] * fo
        fy = feet[:, :, 1:2] + s[:, None, None] * fo
        return jnp.stack([px, py], -1), jnp.stack([fx, fy], -1)

    def sense(self, env, state):
        B = state.qpos.shape[0]
        grid, sole = self.points(env, state.qpos, state.xpos)
        pts = jnp.concatenate([grid, sole.reshape(B, -1, 2)], 1).reshape(-1, 2)
        z, slope = env.heights(pts)
        z, slope, pts = z.reshape(B, -1), slope.reshape(B, -1, 2), pts.reshape(B, -1, 2)
        k = self.n
        zs = with_grad(z[:, :k].reshape(-1), slope[:, :k].reshape(-1, 2), pts[:, :k].reshape(-1, 2),
                       self.scan_grad).reshape(B, k)
        zf = with_grad(z[:, k:].reshape(-1), slope[:, k:].reshape(-1, 2), pts[:, k:].reshape(-1, 2),
                       self.foot_grad).reshape(B, 2, -1)
        return {"scan": zs, "gfoot": jnp.stack([zf[:, :, 0], jnp.max(zf, -1)], -1)}

    def ground(self, state):
        """Mean ground height around the base (the scan points within 0.2 m)."""
        return jnp.mean(state.xi[self.name]["scan"][:, self.near], -1)

    def obs(self, env, state):
        return jnp.clip(state.xi[self.name]["scan"] - state.qpos[:, 2:3] + env.z_stand, -1.0, 1.0) * SCAN_SCALE

    def goal(self, env, state, keys):
        return self.obs(env, state)

    def critic(self, env, state):
        return self.obs(env, state)

    def mirror(self, env, name, x):
        """The grid's lateral axis flipped (y -> -y; the grid is symmetric in y)."""
        sh = x.shape[:-1]
        return x.reshape(sh + (len(SCAN_X), len(SCAN_Y)))[..., ::-1].reshape(sh + (self.n,))
