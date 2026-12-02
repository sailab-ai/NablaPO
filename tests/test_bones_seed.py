"""BONES-SEED helpers without the dataset: the layout fingerprint, the name filter, subsets, the packed-file check."""

import json

import numpy as np
import pytest

from nablapo.tasks.tracking import bones_seed as bs


def _write(path, names, lengths, meta):
    lengths = np.asarray(lengths, np.int64)
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
    F = int(lengths.sum())
    np.savez(path, qpos=np.arange(F * 36, dtype=np.float32).reshape(F, 36), qvel=np.zeros((F, 35), np.float32),
             last=np.repeat((starts + lengths - 1).astype(np.int32), lengths), starts=starts, lengths=lengths,
             names=np.asarray(names), meta=np.asarray(json.dumps(meta)))


def test_fingerprint_and_filter():
    fp = bs.library_fingerprint(["a", "b"], [3, 4])
    assert fp["clips"] == 2 and fp["frames"] == 7 and len(fp["sha"]) == 12
    assert fp["sha"] != bs.library_fingerprint(["a", "b"], [4, 3])["sha"]
    assert any(k in "walk_up_stairs_01" for k in bs.NAME_FILTER) and "box" in bs.NAME_FILTER
    assert not any(k.lower() in "walk_forward_01" for k in bs.NAME_FILTER)


def test_load_verify_and_subset(tmp_path):
    names, lengths = ["c0", "c1", "c2"], [3, 2, 4]
    meta = dict(fps=50.0, bodies=["pelvis"], ref_height="raw", z_sha1="x", **bs.library_fingerprint(names, lengths))
    _write(tmp_path / bs.LIBRARY_FILE, names, lengths, meta)
    with pytest.raises(ValueError):  # not the reported library
        bs.load(str(tmp_path))
    lib = bs.load(str(tmp_path), verify=False)
    sub = bs.subset(lib, ["c2", "c0"])
    assert sub.names == ["c0", "c2"] and list(sub.lengths) == [3, 4] and list(sub.starts) == [0, 3]
    np.testing.assert_array_equal(sub.qpos[3:], lib.qpos[5:9])
    np.testing.assert_array_equal(sub.last, [2, 2, 2, 6, 6, 6, 6])
    with pytest.raises(KeyError):
        bs.subset(lib, ["nope"])
    assert bs.compare(tmp_path / bs.LIBRARY_FILE, tmp_path / bs.LIBRARY_FILE)
