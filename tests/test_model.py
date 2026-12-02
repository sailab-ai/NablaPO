"""The G1 model built from the pinned Menagerie checkout (skipped without it; CPU)."""

import mujoco
import numpy as np
import pytest

from nablapo.data import menagerie_dir
from nablapo.tasks.g1.model import build_model

SCENE = menagerie_dir() / "unitree_g1" / "scene_mjx.xml"
pytestmark = pytest.mark.skipif(not SCENE.exists(), reason="no Menagerie G1 ($MENAGERIE_DIR)")


def test_mjlab_g1():
    m, kp = build_model(SCENE)
    assert (m.nq, m.nv, m.nu, m.ngeom, m.npair) == (36, 35, 29, 69, 502)
    assert not np.any(m.geom_type == mujoco.mjtGeom.mjGEOM_BOX)
    feet = [i for i in range(m.npair) if "_foot" in m.pair(i).name and m.pair(i).name.endswith("_floor")]
    assert len(feet) == 14
    assert m.opt.iterations == 10 and m.opt.timestep == 0.005 and np.all(kp > 0)
