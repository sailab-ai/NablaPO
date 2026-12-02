"""Task registry: built-in task families and tasks installed through the entry-point group ``nablapo.tasks``.

The built-in families are the subpackages of ``nablapo.tasks`` with a ``task`` module: family ``<name>`` is the class
``<Name>Task`` of ``nablapo.tasks.<name>.task`` (found from the package layout, imported only when requested, so a
build that leaves out a family lists exactly the families it ships). Other code registers a task class under a name
(``register``); installed packages add tasks with

    [project.entry-points."nablapo.tasks"]
    mytask = "myext_pkg.tasks:MyTask"

Entry points are read only when the registry is listed or a name that is not built in is requested.
"""

import importlib
import importlib.metadata
import pkgutil

GROUP = "nablapo.tasks"


def _builtin():
    """{family: "module:Class"} of the subpackages of nablapo.tasks that have a task module (nothing is imported)."""
    path = importlib.import_module(__package__).__path__
    out = {}
    for m in pkgutil.iter_modules(path):
        if m.ispkg and any(s.name == "task" for s in pkgutil.iter_modules([f"{p}/{m.name}" for p in path])):
            out[m.name] = f"{__package__}.{m.name}.task:{m.name.capitalize()}Task"
    return out


_BUILTIN = _builtin()
_REGISTERED = {}


def register(name, target):
    """Register a task class (or "module:attr" string) under `name`; a name may be registered once."""
    if name in _REGISTERED or name in _BUILTIN:
        raise ValueError(f"task {name!r} is already registered")
    _REGISTERED[name] = target


def _resolve(target):
    if isinstance(target, str):
        mod, attr = target.split(":")
        return getattr(importlib.import_module(mod), attr)
    return target


def names():
    """Every registered task name: built-in, registered at run time and installed through entry points."""
    eps = {ep.name for ep in importlib.metadata.entry_points(group=GROUP)}
    return sorted(set(_BUILTIN) | set(_REGISTERED) | eps)


def get(name):
    """The task class registered under `name`."""
    if name in _BUILTIN:
        return _resolve(_BUILTIN[name])
    if name in _REGISTERED:
        return _resolve(_REGISTERED[name])
    for ep in importlib.metadata.entry_points(group=GROUP):
        if ep.name == name:
            return ep.load()
    raise KeyError(f"unknown task {name!r}; registered: {names()}")
