"""Checkpoints: plain dictionaries of numpy arrays plus a version field, stored as .npz (no pickled classes).

Pytrees are flattened to "<name>/<key path>" entries; loading fills them back into a template pytree of the same
structure (a freshly initialised learner), so a checkpoint does not depend on module paths. Full checkpoints hold
everything resume needs; light checkpoints hold the actor that evaluation and export read."""

import json
import os
from pathlib import Path

import jax
import numpy as np

FORMAT = "nablapo.ckpt/1"


def _flat(tree):
    leaves, _ = jax.tree_util.tree_flatten_with_path(tree)
    return {jax.tree_util.keystr(p): np.asarray(jax.device_get(v)) for p, v in leaves}


def save(path, trees, meta):
    """trees: {name: pytree}; meta: JSON-serialisable dict (update count, wall clock, ...). Atomic write."""
    path = Path(path)
    arrays = {}
    for name, tree in trees.items():
        for k, v in _flat(tree).items():
            arrays[f"{name}/{k}"] = v
    arrays["__meta__"] = np.frombuffer(json.dumps({"format": FORMAT, **meta}).encode(), np.uint8)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def read(path):
    """(arrays without the meta entry, meta)."""
    with np.load(path) as z:
        arrays = {k: z[k] for k in z.files}
    meta = json.loads(arrays.pop("__meta__").tobytes().decode())
    assert meta.get("format") == FORMAT, f"{path}: not a {FORMAT} checkpoint"
    return arrays, meta


def read_meta(path):
    """The meta entry alone."""
    with np.load(path) as z:
        meta = json.loads(z["__meta__"].tobytes().decode())
    assert meta.get("format") == FORMAT, f"{path}: not a {FORMAT} checkpoint"
    return meta


def names(arrays):
    return sorted({k.split("/", 1)[0] for k in arrays})


def restore(arrays, name, template):
    """The pytree `name` of a checkpoint, in the structure (and dtypes) of template."""
    leaves, treedef = jax.tree_util.tree_flatten_with_path(template)
    out = []
    for p, v in leaves:
        k = f"{name}/{jax.tree_util.keystr(p)}"
        if k not in arrays:
            raise KeyError(f"checkpoint has no entry {k}")
        a = arrays[k]
        assert a.shape == np.shape(v), f"{k}: shape {a.shape} != {np.shape(v)}"
        out.append(a.astype(np.asarray(v).dtype) if hasattr(v, "dtype") else a)
    return jax.tree_util.tree_unflatten(treedef, out)


def latest(directory, pattern="full_*.npz"):
    ck = sorted(Path(directory).glob(pattern))
    return ck[-1] if ck else None
