"""nablapo-setup-warp: build the patched MuJoCo Warp tree (patches/mujoco_warp/README.md) and install it.

  nablapo-setup-warp [DEST] [--no-install]      # DEST default <data dir>/mujoco_warp ($NABLAPO_DATA)

etaoxing/mujoco_warp at the head of its pull request #1 (4af093f, on top of 357a75d), then the patches 0001-0004
shipped with nablapo (git apply), the source-tree check against tree.sha256, and an editable install (pip, no
dependencies) into the running Python environment. An existing DEST that already holds the patched tree is only
checked and installed. scripts/setup_mujoco_warp.sh runs this module. Needs git and network access.
"""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

URL = "https://github.com/etaoxing/mujoco_warp.git"
BASE = "357a75d60a56d67d476942a1b6e54b3045ee8e87"
HEAD = "4af093f02a3f48f0009ca7c916674b928136f310"
_PKG = Path(__file__).resolve().parents[1]
REPO_PATCHES = _PKG.parents[1] / "patches" / "mujoco_warp"     # patches/mujoco_warp of a source checkout
PACKAGED_PATCHES = _PKG / "patches" / "mujoco_warp"            # nablapo/patches/mujoco_warp of the wheel (setup.py)


def patches_dir():
    """The MuJoCo Warp patches of this nablapo: the repository's in a source checkout, else the wheel's copy."""
    return REPO_PATCHES if (REPO_PATCHES / "tree.sha256").is_file() else PACKAGED_PATCHES


def expected_hash(pdir=None):
    lines = [s.strip() for s in ((pdir or patches_dir()) / "tree.sha256").read_text().splitlines()]
    return next(s for s in lines if s and not s.startswith("#"))


def tree_hash(dest):
    """`find mujoco_warp -type f -name '*.py' | LC_ALL=C sort | xargs sha256sum | sha256sum` in dest."""
    dest = Path(dest)
    files = sorted((p.relative_to(dest).as_posix() for p in (dest / "mujoco_warp").rglob("*.py")
                    if p.is_file() and not p.is_symlink()), key=lambda s: s.encode())
    listing = "".join(f"{hashlib.sha256((dest / f).read_bytes()).hexdigest()}  {f}\n" for f in files)
    return hashlib.sha256(listing.encode()).hexdigest()


def git(dest, *args, check=True):
    return subprocess.run(["git", "-C", str(dest), *args], check=check, capture_output=True, text=True)


def build(dest, log=print):
    """Clone, check out and patch the tree in dest unless it already is the patched tree; returns dest."""
    dest = Path(dest)
    pdir = patches_dir()
    want = expected_hash(pdir)
    if not (dest / ".git").is_dir():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", URL, str(dest)], check=True)
    if tree_hash(dest) != want:
        if git(dest, "cat-file", "-e", f"{HEAD}^{{commit}}", check=False).returncode:
            git(dest, "fetch", "-q", "origin", "pull/1/head")
        git(dest, "cat-file", "-e", f"{HEAD}^{{commit}}")
        if git(dest, "status", "--porcelain", "--untracked-files=no").stdout.strip():
            raise SystemExit(f"{dest} has local changes; use a fresh directory")
        git(dest, "-c", "advice.detachedHead=false", "checkout", "-q", "--detach", HEAD)
        git(dest, "merge-base", "--is-ancestor", BASE, "HEAD")
        for p in sorted(pdir.glob("000[1-4]-*.diff")):
            git(dest, "apply", str(p))
            log(f"applied {p.name}")
    got = tree_hash(dest)
    if got != want:
        raise SystemExit(f"patched MuJoCo Warp tree hash {got} != {want} ({pdir / 'tree.sha256'})")
    log(f"MuJoCo Warp tree OK: {dest}")
    return dest


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nablapo-setup-warp", description="Build and install the patched MuJoCo Warp.")
    ap.add_argument("dest", nargs="?", default=None, help="tree directory (default <data dir>/mujoco_warp)")
    ap.add_argument("--no-install", action="store_true", help="build and check the tree only")
    args = ap.parse_args(argv)
    if args.dest:
        dest = Path(args.dest)
    else:
        from ..data import data_dir
        dest = data_dir() / "mujoco_warp"
    build(dest.resolve(), log=lambda s: print(s, flush=True))
    if not args.no_install:
        subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "-e", str(dest.resolve())], check=True,
                       env={**os.environ, "PIP_DISABLE_PIP_VERSION_CHECK": "1"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
