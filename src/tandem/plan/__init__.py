"""Stage 5 Plan: linked stage optimization of the depot energy system and the switching year of every truck.
"""

from .config_loader import MultiStageConfig
from .sequential_optimizer import SequentialStageOptimizer
from .scenario_builder import ScenarioBuilder
from .results_parser import ResultsParser

__all__ = [
    'MultiStageConfig',
    'SequentialStageOptimizer',
    'ScenarioBuilder',
    'ResultsParser',
]

__version__ = '5.2.0'
