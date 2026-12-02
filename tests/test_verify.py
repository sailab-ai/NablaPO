"""The GPU verification report's provenance names the library version, not a repository commit (CPU)."""

import importlib.util
from pathlib import Path

import nablapo

ROOT = Path(__file__).resolve().parents[1]


def test_provenance():
    spec = importlib.util.spec_from_file_location("verify_run", ROOT / "verify" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rec = mod.provenance()
    assert rec["library"] == nablapo.__version__ and "commit" not in rec and "dirty" not in rec
