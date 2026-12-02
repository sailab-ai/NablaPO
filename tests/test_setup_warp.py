"""nablapo-setup-warp: the shipped patches and the tree hash of scripts/setup_mujoco_warp.sh (CPU, no network)."""

import re
import shutil
import subprocess

import pytest

from nablapo.cli import setup_warp


def test_patches_shipped():
    d = setup_warp.patches_dir()
    assert [p.name[:4] for p in sorted(d.glob("000[1-4]-*.diff"))] == ["0001", "0002", "0003", "0004"]
    assert re.fullmatch("[0-9a-f]{64}", setup_warp.expected_hash(d))


@pytest.mark.skipif(not (shutil.which("sha256sum") and shutil.which("xargs")), reason="needs coreutils")
def test_tree_hash_matches_the_shell_recipe(tmp_path):
    for rel, text in [("mujoco_warp/__init__.py", "x = 1\n"), ("mujoco_warp/_src/B.py", "b\n"),
                      ("mujoco_warp/_src/a.py", "a\n"), ("mujoco_warp/_src/c.txt", "not hashed\n")]:
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    shell = subprocess.run("find mujoco_warp -type f -name '*.py' | LC_ALL=C sort | xargs sha256sum | sha256sum",
                           shell=True, cwd=tmp_path, capture_output=True, text=True, check=True).stdout.split()[0]
    assert setup_warp.tree_hash(tmp_path) == shell
