"""HOI reference clips: robot and object trajectories at the control rate.

OmniRetarget loader: the robot-object clips of the Hugging Face dataset omniretarget/OmniRetarget_Dataset
(robot-object.zip, MIT licence; the motions are retargeted from OMOMO), downloaded and unpacked by the user
(scripts/download_omniretarget.sh); the directory of the unpacked `*.npz` files is given by the config
(task.data_dir) or $OMNIRETARGET_DIR. Each file holds `fps` and `qpos` (T, 43): the robot base [qw qx qy qz x y z],
the 29 G1 joints in the order of the model's actuators and the object [qw qx qy qz x y z]. Clips are resampled to
50 Hz (linear; normalised-lerp quaternions with sign continuity) and their velocities taken by central differences
(free joints: world linear velocity, body-frame angular velocity). Processed clips are cached under the data
directory (nablapo.data), keyed by the source file's sha256.
"""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...data import cache_dir, sha256

FIELDS = ("qpos", "qvel")


@dataclass
class HoiLibrary:
    """Concatenated clips at the control rate: qpos (F, 7 + nu + 7) = robot root, joints, object pose; qvel (F, 6 +
    nu + 6); last[f] the last frame of the clip containing f."""
    qpos: np.ndarray
    qvel: np.ndarray
    last: np.ndarray
    names: list
    starts: np.ndarray
    fps: float
    source: dict

    @property
    def lengths(self):
        return np.asarray([self.last[s] - s + 1 for s in self.starts])


def omniretarget_dir(data_dir=""):
    d = data_dir or os.environ.get("OMNIRETARGET_DIR", "")
    if not d:
        raise FileNotFoundError("no OmniRetarget robot-object directory: set task.data_dir or $OMNIRETARGET_DIR "
                                "(scripts/download_omniretarget.sh)")
    return Path(d)


def omni_to_mj(q):
    """OmniRetarget qpos (T, 43) -> MuJoCo's layout: base [x y z qw qx qy qz], joints, object [x y z qw qx qy qz]."""
    q = np.asarray(q, np.float64)
    return np.concatenate([q[:, 4:7], q[:, 0:4], q[:, 7:36], q[:, 40:43], q[:, 36:40]], 1)


def _quat_mul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def _quat_log_vec(q):
    q = q * np.sign(q[..., :1] + 1e-12)
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2 * np.arctan2(s, q[..., :1])
    return np.where(s > 1e-9, v / np.maximum(s, 1e-12) * ang, 2 * v)


def resample(qpos, fps, dt=0.02):
    """qpos (T, 43) in MuJoCo's layout at fps -> (qpos (T', 43), qvel (T', 41)) at 1 / dt."""
    T = len(qpos)
    t_src = np.arange(T) / fps
    t_new = np.arange(0.0, t_src[-1] + 1e-9, dt)
    quats = (3, 39)
    q = qpos.copy()
    for a in quats:
        for i in range(1, T):
            if np.dot(q[i, a:a + 4], q[i - 1, a:a + 4]) < 0:
                q[i, a:a + 4] *= -1
    out = np.stack([np.interp(t_new, t_src, q[:, k]) for k in range(q.shape[1])], 1)
    for a in quats:
        out[:, a:a + 4] /= np.linalg.norm(out[:, a:a + 4], axis=1, keepdims=True)
    n = len(out)
    v = np.zeros((n, q.shape[1] - 2))
    i0, i1 = np.clip(np.arange(n) - 1, 0, n - 1), np.clip(np.arange(n) + 1, 0, n - 1)
    h = (i1 - i0)[:, None] * dt
    dq = (out[i1] - out[i0]) / h
    v[:, 0:3] = dq[:, 0:3]
    v[:, 6:35] = dq[:, 7:36]
    v[:, 35:38] = dq[:, 36:39]
    conj = np.array([1.0, -1.0, -1.0, -1.0])
    for qa, va in ((3, 3), (39, 38)):
        dqr = _quat_mul(out[i0, qa:qa + 4] * conj, out[i1, qa:qa + 4])
        v[:, va:va + 3] = _quat_log_vec(dqr) / h
    return out, v


def process_clip(raw_qpos, fps, dt=0.02):
    return resample(omni_to_mj(raw_qpos), fps, dt)


def load_omniretarget(directory, names, dt=0.02):
    """The clips `names` (file stems) of an OmniRetarget robot-object directory as one HoiLibrary; per-clip results
    are cached."""
    directory = Path(directory)
    cdir = cache_dir("hoi", "omniretarget")
    tag = f"{1 / dt:g}hz"
    parts, starts, last, source, off = [], [], [], {}, 0
    for name in names:
        src = directory / f"{name}.npz"
        if not src.exists():
            raise FileNotFoundError(f"no clip {src}")
        digest = sha256(src)
        source[name] = digest
        cache = cdir / f"{name}_{tag}_{digest[:12]}.npz"
        if cache.exists():
            with np.load(cache) as z:
                part = tuple(z[k] for k in FIELDS)
        else:
            with np.load(src) as z:
                part = process_clip(z["qpos"], float(z["fps"]), dt)
            tmp = cache.with_name(cache.name + ".tmp")
            with open(tmp, "wb") as f:
                np.savez(f, **dict(zip(FIELDS, part)))
            os.replace(tmp, cache)
        parts.append(part)
        starts.append(off)
        last.append(np.full(len(part[0]), off + len(part[0]) - 1))
        off += len(part[0])
    cat = lambda i: np.concatenate([p[i] for p in parts]).astype(np.float32)  # noqa: E731
    return HoiLibrary(qpos=cat(0), qvel=cat(1), last=np.concatenate(last), names=list(names),
                      starts=np.asarray(starts), fps=1.0 / dt, source=source)
