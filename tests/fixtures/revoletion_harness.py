"""
Thin harness around `revoletion.run.SimulationRun` for real, single-scenario solver runs
in tests. Mirrors exactly what `python -m revoletion` does (see revoletion/__main__.py),
minus argument parsing, so the tests exercise the real, documented execution path rather
than an ad hoc shortcut.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from revoletion.optimization import OptimizationBackend
from revoletion.run import SimulationRun
from revoletion.scenario import SimulationPaths
from revoletion.simulation import SimulationSettings
from tests.fixtures.solvers import scenario_solver


@dataclass
class ScenarioRunResult:
    status: str
    exception: str | None
    output_dir: Path
    flows: pd.DataFrame | None  # MultiIndex (block, key) columns, per-timestep, only set if successful


def run_scenario(scenario_csv: Path, output_dir: Path) -> ScenarioRunResult:
    """Solve `scenario_csv` via the real REVOL-E-TION execution path and load its results.

    The solver is Gurobi where a valid licence exists, otherwise HiGHS (tests/fixtures/solvers.py).
    """
    header = pd.read_csv(scenario_csv, nrows=0)
    data_columns = [c for c in header.columns if c not in ("block", "key")]
    if len(data_columns) != 1:
        raise ValueError(f"Expected exactly one scenario column in {scenario_csv}, found {data_columns}")
    name = data_columns[0]

    paths = SimulationPaths.from_plain_paths(scenario=scenario_csv, output=output_dir)
    settings = SimulationSettings(solver=scenario_solver(), backend=OptimizationBackend.OEMOF, largescalemode=False)

    SimulationRun(paths=paths, settings=settings).execute()

    status_df = pd.read_csv(paths.status, index_col=0)
    status = status_df.loc[name, "status"]
    exception = status_df.loc[name, "exception"] if "exception" in status_df.columns else None
    # REVOL-E-TION reports an infeasible model as "infeasible" under Gurobi, but under HiGHS Pyomo refuses to load
    # the missing solution and the run ends as "failed" with this message. Both mean the same, so the tests see one.
    if status == "failed" and isinstance(exception, str) and "A feasible solution was not found" in exception:
        status = "infeasible"

    flows = None
    if status == "successful":
        feather_path = paths.create_result_path(suffix=f"{name}_results_ts.feather")
        flows_raw = pd.read_feather(feather_path)
        flows_raw = flows_raw.set_index(flows_raw.columns[0])
        flows = flows_raw
        flows.columns = pd.MultiIndex.from_tuples(
            tuples=[tuple(col.split("/", 1)) if isinstance(col, str) else col for col in flows.columns]
        )

    return ScenarioRunResult(status=status, exception=exception, output_dir=paths.output, flows=flows)
