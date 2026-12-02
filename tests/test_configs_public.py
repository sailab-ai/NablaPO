"""Every config of configs/ resolves and is approved in the manifest, in this tree and in the exported tree (CPU)."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_tool(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_manifest():
    tool = load_tool("check_configs")
    assert tool.check(export_tree=True) == []
    if tool.EXPORT_EXCLUDE.is_file():  # the full repository: the configs left out of the export are checked as well
        assert tool.check() == []
