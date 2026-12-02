"""Build hook (the project metadata is in pyproject.toml): the wheel carries the repository's configs/ (technique
blocks, evaluation protocols, paper, demo and bench configs, MANIFEST.toml) and patches/mujoco_warp/ as the package
data nablapo/configs and nablapo/patches/mujoco_warp, the fallbacks of nablapo.config.loader.shipped_configs() and
nablapo.cli.setup_warp outside a source checkout."""

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent
SHIPPED = ("configs", "patches/mujoco_warp")  # repository directories copied to nablapo/<same path>


class BuildPy(build_py):
    def run(self):
        super().run()
        for d in SHIPPED:
            src_dir = ROOT / d
            if not src_dir.is_dir():
                raise FileNotFoundError(f"{src_dir}: the build needs the repository's {d}/")
            for src in sorted(p for p in src_dir.rglob("*") if p.is_file()):
                out = Path(self.build_lib) / "nablapo" / d / src.relative_to(src_dir)
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, out)


setup(cmdclass={"build_py": BuildPy})
