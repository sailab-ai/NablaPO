"""Auxiliary models of the learner: small models a task's reward reads, fit by the learner on its own rollouts.

register_aux(name, init, update) registers one; learner.aux lists the ones a run uses. For each:

  init(key, env) -> state             a pytree of arrays (fixed shapes), once at start-up
  update(state, batch, key) -> state  once per update (inside jit), on that update's BPTT window records: batch is
                                      the window's per-step dict (H, n, ...) with "cobs" (critic inputs), "r", "done",
                                      "terms" and, for tasks with TaskEnv.aux_record(state), "aux" (its record of every
                                      state reached)

The states ride in the task tables as "aux/<name>" (traced program arguments, so an update changes no compiled
program); a task reads them in its bind() (the terrain family: env.aux[name]). A reward term evaluated on them is
differentiated with respect to the simulated states like any other term; the models' own parameters are constants of
the window. States are saved in full checkpoints ("aux") and restored on resume. Installed packages may also
register models through the entry-point group "nablapo.aux" (an object with init and update)."""

import importlib.metadata
from dataclasses import dataclass
from typing import Callable

GROUP = "nablapo.aux"
_AUX = {}


@dataclass(frozen=True)
class AuxModel:
    name: str
    init: Callable
    update: Callable
    help: str = ""


def register_aux(name, init, update, help=""):
    if name in _AUX:
        raise ValueError(f"auxiliary model {name!r} is already registered")
    _AUX[name] = AuxModel(name, init, update, help)
    return _AUX[name]


def get(name):
    if name not in _AUX:
        for ep in importlib.metadata.entry_points(group=GROUP):
            if ep.name == name:
                obj = ep.load()
                register_aux(name, obj.init, obj.update, getattr(obj, "help", ""))
    if name not in _AUX:
        raise KeyError(f"unknown auxiliary model {name!r}; registered: {sorted(_AUX)}")
    return _AUX[name]


def names():
    return sorted(set(_AUX) | {ep.name for ep in importlib.metadata.entry_points(group=GROUP)})
