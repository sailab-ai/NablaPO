"""Task registry: registration and lookup (CPU)."""

import pytest

from nablapo.tasks import registry


def test_register_and_get():
    class Dummy:
        name = "dummy_test_task"

    registry.register("dummy_test_task", Dummy)
    assert registry.get("dummy_test_task") is Dummy
    assert "dummy_test_task" in registry.names()
    with pytest.raises(ValueError):
        registry.register("dummy_test_task", Dummy)
    with pytest.raises(KeyError):
        registry.get("no_such_task")


def test_builtin_families_from_package_layout():
    """Built-in families are the subpackages of nablapo.tasks with a task module (g1 is a shared base, not a family)."""
    assert registry._BUILTIN["tracking"] == "nablapo.tasks.tracking.task:TrackingTask"
    assert "g1" not in registry._BUILTIN and "tracking" in registry.names()
