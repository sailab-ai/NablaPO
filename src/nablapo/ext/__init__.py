"""Mount point of extension packages.

An installed package registers itself in the entry-point group ``nablapo.extensions``::

    [project.entry-points."nablapo.extensions"]
    myext = "myext_pkg"

and is then importable as ``nablapo.ext.myext``: the name is bound to the registered module itself (not a copy), so
``nablapo.ext.myext is myext_pkg``. Nothing is looked up or imported until a name under ``nablapo.ext`` is used;
``import nablapo`` loads no extension.
"""

import importlib
import importlib.abc
import importlib.metadata
import importlib.util
import sys

GROUP = "nablapo.extensions"


def available():
    """{name: entry point} of the installed extensions (nothing is imported)."""
    return {ep.name: ep for ep in importlib.metadata.entry_points(group=GROUP)}


def load(name):
    """The module registered as extension `name`, bound as nablapo.ext.<name>; KeyError if none is installed."""
    full = f"{__name__}.{name}"
    if full in sys.modules:
        return sys.modules[full]
    eps = available()
    if name not in eps:
        raise KeyError(f"no extension {name!r} installed (entry-point group {GROUP!r}; installed: {sorted(eps)})")
    mod = importlib.import_module(eps[name].value.split(":", 1)[0])
    sys.modules[full] = mod
    setattr(sys.modules[__name__], name, mod)
    return mod


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    try:
        return load(name)
    except KeyError as e:
        raise AttributeError(str(e)) from None


class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Resolves `import nablapo.ext.<name>` to the registered module."""

    def find_spec(self, fullname, path=None, target=None):
        prefix = __name__ + "."
        if not fullname.startswith(prefix) or "." in fullname[len(prefix):]:
            return None
        if fullname[len(prefix):] not in available():
            return None
        return importlib.util.spec_from_loader(fullname, self)

    def create_module(self, spec):
        return load(spec.name.rsplit(".", 1)[1])

    def exec_module(self, module):
        pass


if not any(isinstance(f, _Finder) for f in sys.meta_path):
    sys.meta_path.append(_Finder())
