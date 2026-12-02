"""The terrain family: G1 locomotion over a TerrainSource's tiles, with a height scan (docs/terrain.md).

Public names: TerrainSource, Geometry (source), BasicGenerator, GeneratorConfig (generator), Component, LaneCommand,
GaitClock, StaticLevels, RewardTerm, EvalScenario and the register_* functions (hooks), HeightScan (sensors),
TerrainTask (task); importing the package registers the built-in source, command, clock, levels and scenarios.
"""

from .hooks import (Component, EvalScenario, GaitClock, LaneCommand, RewardTerm, StaticLevels, register_clock,  # noqa: F401
                    register_command, register_component, register_eval,
                    register_levels, register_metric, register_source, register_term)
from .generator import BasicGenerator, GeneratorConfig  # noqa: F401
from .source import Geometry, TerrainSource  # noqa: F401
from . import evaluate as _evaluate  # noqa: F401,E402  (registers the built-in evaluation scenarios)
