"""Stage 5 Plan: linked stage optimization of the depot energy system and the switching year of every truck."""

from .config_loader import MultiStageConfig
from .sequential_optimizer import SequentialStageOptimizer
from .scenario_builder import ScenarioBuilder
from .results_parser import ResultsParser

# One version for the whole distribution, kept in tandem/__init__.py (a separate 5.2.0 until v6.1.1).
from tandem import __version__ as __version__

__all__ = [
    "MultiStageConfig",
    "SequentialStageOptimizer",
    "ScenarioBuilder",
    "ResultsParser",
]
