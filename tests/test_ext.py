"""The extension mount: an installed package is nablapo.ext.<name> itself, and nothing loads before it is used."""

import importlib
import importlib.metadata
import subprocess
import sys
import textwrap


def test_import_loads_no_extension():
    code = "import sys, nablapo; print(any(m.startswith('nablapo.ext') for m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "False"


def test_mount_dummy_package(tmp_path, monkeypatch):
    pkg = tmp_path / "dummy_ext_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("VALUE = 42\n")
    dist = tmp_path / "dummy_ext_pkg-0.0.1.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text("Metadata-Version: 2.1\nName: dummy-ext-pkg\nVersion: 0.0.1\n")
    (dist / "entry_points.txt").write_text(textwrap.dedent("""\
        [nablapo.extensions]
        dummy = dummy_ext_pkg
    """))
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    import nablapo.ext as ext
    assert "dummy" in ext.available()
    import dummy_ext_pkg
    mod = importlib.import_module("nablapo.ext.dummy")
    assert mod is dummy_ext_pkg and mod.VALUE == 42
    assert ext.dummy is dummy_ext_pkg
    sys.modules.pop("nablapo.ext.dummy", None)
