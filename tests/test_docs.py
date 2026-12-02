"""docs/configuration.md matches the config dataclasses (CPU)."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_configuration_doc_up_to_date():
    spec = importlib.util.spec_from_file_location("gen", ROOT / "tools" / "gen_config_doc.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--check"]) == 0
